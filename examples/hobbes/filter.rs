use std::cell::{Cell, RefCell};

use bullet_lib::game::formats::viriformat::{
    chess::{board::Board, chessmove::Move},
    dataformat::{Filter, WDL},
};
use rand::{Rng, rng};

fn piece_count_acceptance(board: &Board) -> f64 {
    #[rustfmt::skip]
    const DESIRED_DISTRIBUTION: [f64; 33] = [
        0.018411966423, 0.020641545085, 0.022727271053,
        0.024669162740, 0.026467201733, 0.028121406444,
        0.029631758462, 0.030998276198, 0.032220941240,
        0.033299772000, 0.034234750067, 0.035025893853,
        0.035673184944, 0.036176641754, 0.036536245870,
        0.036752015705, 0.036823932846, 0.036752015705,
        0.036536245870, 0.036176641754, 0.035673184944,
        0.035025893853, 0.034234750067, 0.033299772000,
        0.032220941240, 0.030998276198, 0.029631758462,
        0.028121406444, 0.026467201733, 0.024669162740,
        0.022727271053, 0.020641545085, 0.018411966423,
    ];

    thread_local! {
        static PIECE_COUNT_STATS: RefCell<[u64; 33]> = const { RefCell::new([0; 33]) };
        static PIECE_COUNT_TOTAL: Cell<u64> = const { Cell::new(0) };
    }

    let pc = board.pieces.occupied().count() as usize;
    let count = PIECE_COUNT_STATS.with_borrow_mut(|stats| {
        stats[pc] += 1;
        stats[pc]
    });
    let total = PIECE_COUNT_TOTAL.with(|t| {
        let total = t.get() + 1;
        t.set(total);
        total
    });
    let frequency = count as f64 / total as f64;

    let acceptance = 0.5 * DESIRED_DISTRIBUTION[pc] / frequency;
    acceptance.clamp(0., 1.)
}

fn score_acceptance(eval: i16) -> f64 {
    const FACTOR: f64 = 0.75;
    const BUCKET_WIDTH: i32 = 100;
    const MAX_BUCKET: i32 = 50;
    const BUCKETS: usize = 2 * MAX_BUCKET as usize + 1;

    // Steps of 100 between -5000 -> 5000
    #[rustfmt::skip]
    const DESIRED_DISTRIBUTION: [f64; BUCKETS] = [
        0.000298923874, 0.000298923874, 0.000298923874, 0.000398565165, 0.000398565165,
        0.000498206457, 0.000597847748, 0.000597847748, 0.000697489039, 0.000797130331,
        0.000996412914, 0.001096054205, 0.001195695496, 0.001394978079, 0.001594260662,
        0.001793543244, 0.001992825827, 0.002291749701, 0.002590673575, 0.002789956158,
        0.003088880032, 0.003387803906, 0.003686727780, 0.003985651654, 0.004184934237,
        0.004384216819, 0.004583499402, 0.004782781985, 0.004782781985, 0.004782781985,
        0.004683140694, 0.004683140694, 0.004782781985, 0.004782781985, 0.004782781985,
        0.004882423276, 0.005081705859, 0.005579912316, 0.006775607812, 0.009266640096,
        0.013351933041, 0.019031486648, 0.025607811877, 0.031586289358, 0.035073734556,
        0.038062973296, 0.042646472698, 0.046632124352, 0.049920286967, 0.052112395377,
        0.052809884416, 0.052112395377, 0.049920286967, 0.046632124352, 0.042646472698,
        0.038062973296, 0.035073734556, 0.031586289358, 0.025607811877, 0.019031486648,
        0.013351933041, 0.009266640096, 0.006775607812, 0.005579912316, 0.005081705859,
        0.004882423276, 0.004782781985, 0.004782781985, 0.004782781985, 0.004683140694,
        0.004683140694, 0.004782781985, 0.004782781985, 0.004782781985, 0.004583499402,
        0.004384216819, 0.004184934237, 0.003985651654, 0.003686727780, 0.003387803906,
        0.003088880032, 0.002789956158, 0.002590673575, 0.002291749701, 0.001992825827,
        0.001793543244, 0.001594260662, 0.001394978079, 0.001195695496, 0.001096054205,
        0.000996412914, 0.000797130331, 0.000697489039, 0.000597847748, 0.000597847748,
        0.000498206457, 0.000398565165, 0.000398565165, 0.000298923874, 0.000298923874,
        0.000298923874,
    ];

    thread_local! {
        static SCORE_STATS: RefCell<[u64; BUCKETS]> = const { RefCell::new([0; BUCKETS]) };
        static SCORE_TOTAL: Cell<u64> = const { Cell::new(0) };
    }

    let bucket = (i32::from(eval) + BUCKET_WIDTH / 2).div_euclid(BUCKET_WIDTH);
    let index = (bucket.clamp(-MAX_BUCKET, MAX_BUCKET) + MAX_BUCKET) as usize;
    let count = SCORE_STATS.with_borrow_mut(|stats| {
        stats[index] += 1;
        stats[index]
    });
    let total = SCORE_TOTAL.with(|t| {
        let total = t.get() + 1;
        t.set(total);
        total
    });
    let frequency = count as f64 / total as f64;

    let acceptance = FACTOR * DESIRED_DISTRIBUTION[index] / frequency;
    acceptance.clamp(0., 1.)
}

pub fn should_keep(board: &Board, mv: Move, eval: i16, wdl: f32) -> bool {
    const DEFAULT_VIRI_FILTER: Filter = Filter {
        min_ply: 16,
        min_pieces: 4,
        filter_tactical: true,
        filter_check: true,
        filter_castling: true,
        max_eval: 10000,
        max_eval_incorrectness: 2500,
        random_fen_skipping: true,
        random_fen_skip_probability: 0.15,

        wdl_filtered: false,

        wdl_model_params_a: [0.0; 4],
        wdl_model_params_b: [0.0; 4],
        material_min: 17,
        material_max: 78,
        mom_target: 58,
        wdl_heuristic_scale: 1.0,
    };
    let mut rng = rng();
    let wdl = match wdl {
        1.0 => WDL::Win,
        0.5 => WDL::Draw,
        0.0 => WDL::Loss,
        _ => unreachable!(),
    };

    !DEFAULT_VIRI_FILTER.should_filter(mv, eval as i32, board, wdl, &mut rng)
        && rng.random_bool(score_acceptance(eval))
        && rng.random_bool(piece_count_acceptance(board))
}
