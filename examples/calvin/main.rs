#[path = "../hobbes/filter.rs"]
mod filter;

use bullet_lib::{
    game::{
        formats::bulletformat::ChessBoard,
        inputs::{ChessBucketsMirrored, SparseInputType, get_num_buckets},
        outputs::{MaterialCount, OutputBuckets},
    },
    trainer::schedule::{
        lr::{self, LrScheduler},
        wdl::{self, WdlScheduler},
    },
    value::{
        loader::{ViriBinpackLoader, viribinpack::ViriFilter},
        save::save_to_checkpoint,
    },
};
use bullet_trainer::{
    model::{
        DenseInput, InitSettings, ModelDefinition, ModelInputs, ModelInputsMapper, ModelWeights, SavedFormat,
        SparseInput,
    },
    optimiser::{
        Optimiser,
        adam::{AdamW, AdamWParams},
    },
    reader::ReadMapLoader,
    run::{DefaultDevice, TrainingSchedule, TrainingSteps, train},
};

const NET_NAME: &str = "calvin1024_16b_ml";
const READ_BUF_MB: usize = 8192;
const READ_THREADS: usize = 8;
const MAP_THREADS: u8 = 8;
const SAVE_RATE: usize = 32;
const DATA_PATH_1: &str = "/workspace/data/hobbes-all.vf";
const DATA_PATH_2: &str = "/workspace/data/hobbes-best.vf";

const SUPERBATCHES_STAGE0: usize = 100;
const SUPERBATCHES_STAGE1: usize = 800;
const SUPERBATCHES_STAGE2: usize = 200;
const L1: usize = 1024;
const L2: usize = 16;
const L3: usize = 32;
const Q0: i16 = 255;
const Q1: i16 = 128;
const Q: i16 = 64;
const INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);
const OUTPUT_BUCKETS: usize = 8;

const FT_SHIFT: usize = 8;
const FT_SHIFT_SCALE: f32 = Q0 as f32 / ((1 << FT_SHIFT) as f32);
const I8_RANGE: f32 = i8::MAX as f32 / (Q1 as f32);
const L1_RANGE: f32 = I8_RANGE * FT_SHIFT_SCALE * FT_SHIFT_SCALE;

#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];

fn main() {
    let psqt = ChessBucketsMirrored::new(BUCKET_LAYOUT);
    let output_buckets = MaterialCount::<OUTPUT_BUCKETS>;

    let inputs = ModelInputs::default()
        .add_sparse("stm/psqt", (psqt.num_inputs(), 1), psqt.max_active())
        .add_sparse("ntm/psqt", (psqt.num_inputs(), 1), psqt.max_active())
        .add_sparse("buckets", (OUTPUT_BUCKETS, 1), 1)
        .add_dense("targets", (1, 1));

    let defn = ModelDefinition::build(&inputs, |builder, (((stm_psqt, ntm_psqt), output_buckets), target)| {
        let l0f = builder.new_weights("l0/fac", (L1, 768), InitSettings::Zeroed);
        let mut l0 = builder.new_affine("l0/", psqt.num_inputs(), L1);
        l0.init_with_effective_input_size(32);
        l0.weights = l0.weights + l0f.repeat(INPUT_BUCKETS);

        let l1 = builder.new_affine("l1/", L1, OUTPUT_BUCKETS * L2);
        let l2 = builder.new_affine("l2/", L2 * 2, OUTPUT_BUCKETS * L3);
        let l3 = builder.new_affine("l3/", L3, OUTPUT_BUCKETS);

        let ft = |psqt, start, end| l0.slice(start, end).forward(psqt).crelu();
        let stm_hidden = ft(stm_psqt, 0, L1 / 2) * ft(stm_psqt, L1 / 2, L1);
        let ntm_hidden = ft(ntm_psqt, 0, L1 / 2) * ft(ntm_psqt, L1 / 2, L1);
        let l0_out = stm_hidden.concat(ntm_hidden);

        let l0_out_norm = l0_out.reduce_sum_rows() / (L1 as f32);

        let l1_out = l1.forward(l0_out).select(output_buckets);
        let hl2 = l1_out.concat(l1_out.abs_pow(2.0)).crelu();

        let l2_out = l2.forward(hl2).select(output_buckets);
        let hl3 = l2_out.crelu();

        let l3_out = l3.forward(hl3).select(output_buckets);

        let loss = l3_out.sigmoid().squared_error(target);

        let loss = loss + 0.005 * l0_out_norm;

        (Some(loss.reduce_sum_batch()), vec![("output".to_string(), l3_out)])
    });

    let weights = ModelWeights::new(&defn, 12412421);
    let device = DefaultDevice::new(0).unwrap();
    let params = AdamWParams::default();

    let mut optimiser = Optimiser::<_, AdamW<_>>::new(defn, weights, device, params).unwrap();

    let l0_clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    optimiser.set_params_for_weight("l0/fac", l0_clip);
    optimiser.set_params_for_weight("l0/w", l0_clip);

    let l1_clip = AdamWParams { max_weight: L1_RANGE, min_weight: -L1_RANGE, ..Default::default() };
    optimiser.set_params_for_weight("l1/w", l1_clip);

    let saved_format = vec![
        SavedFormat::id("l0/w")
            .transform(|weights, values| {
                let fac = weights.get("l0/fac").values.f32().repeat(INPUT_BUCKETS);
                assert_eq!(values.len(), fac.len());
                values.iter().zip(fac).map(|(&a, b)| a + b).collect()
            })
            .round()
            .quantise::<i16>(Q0),
        SavedFormat::id("l0/b").round().quantise::<i16>(Q0),
        SavedFormat::id("l1/w")
            .transform(|_, values| values.iter().map(|f| f / (FT_SHIFT_SCALE * FT_SHIFT_SCALE)).collect())
            .round()
            .quantise::<i8>(Q1),
        SavedFormat::id("l1/b").round().quantise::<i32>(i32::from(Q) * 256),
        SavedFormat::id("l2/w").round().quantise::<i32>(i32::from(Q)),
        SavedFormat::id("l2/b").round().quantise::<i32>(i32::from(Q).pow(3)),
        SavedFormat::id("l3/w").round().quantise::<i32>(i32::from(Q)),
        SavedFormat::id("l3/b").round().quantise::<i32>(i32::from(Q).pow(4)),
    ];

    let reader_1 =
        ViriBinpackLoader::new(DATA_PATH_1, READ_BUF_MB, READ_THREADS, ViriFilter::Custom(filter::should_keep));
    let reader_2 =
        ViriBinpackLoader::new(DATA_PATH_2, READ_BUF_MB, READ_THREADS, ViriFilter::Custom(filter::should_keep));

    let params = (&inputs, psqt, output_buckets);

    let mut run = |stage, end_superbatch, lr_schedule, mapper, reader: &ViriBinpackLoader| {
        train(
            &mut optimiser,
            TrainingSchedule {
                steps: TrainingSteps {
                    batch_size: 16_384 * 8,
                    batches_per_superbatch: 6104 / 8,
                    start_superbatch: 1,
                    end_superbatch,
                },
                lr_schedule,
                log_rate: 128,
                track_grad_norms: false,
            },
            ReadMapLoader::new(reader.clone(), mapper, MAP_THREADS),
            |_, _, _| {},
            |optimiser, step| {
                let superbatch = step.superbatch();
                if superbatch.is_multiple_of(SAVE_RATE) || superbatch == step.final_superbatch() {
                    let name = format!("{NET_NAME}-stage{stage}-{superbatch}");
                    save_to_checkpoint(optimiser, &saved_format, &format!("checkpoints/{name}"));
                    println!("Saved [{name}]");
                }
            },
        )
        .unwrap();
    };

    const WARMUP_SBS: usize = SUPERBATCHES_STAGE0 / 2;
    const COOLDOWN_SBS: usize = SUPERBATCHES_STAGE0 - WARMUP_SBS;
    run(
        0,
        SUPERBATCHES_STAGE0,
        lr::Sequence {
            first: lr::LinearDecayLR { initial_lr: 1e-4, final_lr: 5e-3, final_superbatch: WARMUP_SBS },
            second: lr::LinearDecayLR { initial_lr: 5e-3, final_lr: 1e-4, final_superbatch: COOLDOWN_SBS },
            first_scheduler_final_superbatch: WARMUP_SBS,
        }
        .boxed(),
        make_inputs_mapper(params, wdl::ConstantWDL { value: 0.2 }),
        &reader_1,
    );

    run(
        1,
        SUPERBATCHES_STAGE1,
        lr::LinearDecayLR { initial_lr: 1e-3, final_lr: 1e-6, final_superbatch: SUPERBATCHES_STAGE1 }.boxed(),
        make_inputs_mapper(params, wdl::LinearWDL { start: 0.2, end: 0.5 }),
        &reader_1,
    );

    run(
        2,
        SUPERBATCHES_STAGE2,
        lr::LinearDecayLR { initial_lr: 1e-5, final_lr: 1e-7, final_superbatch: SUPERBATCHES_STAGE2 }.boxed(),
        make_inputs_mapper(params, wdl::ConstantWDL { value: 1.0 }),
        &reader_2,
    );
}

type InputTy = (((SparseInput, SparseInput), SparseInput), DenseInput<f32>);

fn make_inputs_mapper(
    (inputs, psqt, output_buckets): (&ModelInputs<InputTy>, ChessBucketsMirrored, impl OutputBuckets<ChessBoard>),
    wdl: impl WdlScheduler,
) -> ModelInputsMapper<ChessBoard> {
    ModelInputsMapper::build(inputs, move |pos, step, (((stm_psqt, ntm_psqt), bucket), target)| {
        let mut cnt = 0;
        psqt.map_features(pos, |stm, ntm| {
            stm_psqt[cnt] = stm.try_into().unwrap();
            ntm_psqt[cnt] = ntm.try_into().unwrap();
            cnt += 1;
        });

        if cnt < psqt.max_active() {
            stm_psqt[cnt] = -1;
            ntm_psqt[cnt] = -1;
        }

        bucket[0] = i32::from(output_buckets.bucket(pos));

        let result = f32::from(pos.result) / 2.0;
        let score = 1.0 / (1.0 + (f32::from(-pos.score) / 400.0).exp());
        let lambda = wdl.blend(step.batch(), step.superbatch(), step.final_superbatch());
        assert!((0.0..=1.0).contains(&lambda), "WDL lambda must be in [0, 1]");
        target[0] = lambda * result + (1. - lambda) * score;
    })
}
