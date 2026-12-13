export const ADAMW_SHADER = /* wgsl */ `
struct Config {
  length: u32,
  step: u32,
  learning_rate: f32,
  beta1: f32,
  beta2: f32,
  epsilon: f32,
  weight_decay: f32,
  _pad: f32,
};
@group(0) @binding(0) var<storage, read_write> parameters: array<f32>;
@group(0) @binding(1) var<storage, read> gradients: array<f32>;
@group(0) @binding(2) var<storage, read_write> first_moment: array<f32>;
@group(0) @binding(3) var<storage, read_write> second_moment: array<f32>;
@group(0) @binding(4) var<uniform> config: Config;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= config.length) { return; }
  let gradient = gradients[index];
  let first = config.beta1 * first_moment[index] + (1.0 - config.beta1) * gradient;
  let second = config.beta2 * second_moment[index] + (1.0 - config.beta2) * gradient * gradient;
  let first_correction = 1.0 - pow(config.beta1, f32(config.step));
  let second_correction = 1.0 - pow(config.beta2, f32(config.step));
  let first_hat = first / first_correction;
  let second_hat = second / second_correction;
  let update = first_hat / (sqrt(second_hat) + config.epsilon);
  parameters[index] = parameters[index] * (1.0 - config.learning_rate * config.weight_decay)
    - config.learning_rate * update;
  first_moment[index] = first;
  second_moment[index] = second;
}
`;

/** Applies AdamW using CPU-canonical next moments; only parameters need readback. */
export const ADAMW_APPLY_SHADER = /* wgsl */ `
struct Config {
  length: u32,
  step: u32,
  learning_rate: f32,
  beta1: f32,
  beta2: f32,
  epsilon: f32,
  weight_decay: f32,
  _pad: f32,
};
@group(0) @binding(0) var<storage, read_write> parameters: array<f32>;
@group(0) @binding(1) var<storage, read> first_moment: array<f32>;
@group(0) @binding(2) var<storage, read> second_moment: array<f32>;
@group(0) @binding(3) var<uniform> config: Config;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= config.length) { return; }
  let first_hat = first_moment[index] / (1.0 - pow(config.beta1, f32(config.step)));
  let second_hat = second_moment[index] / (1.0 - pow(config.beta2, f32(config.step)));
  let update = first_hat / (sqrt(second_hat) + config.epsilon);
  parameters[index] = parameters[index] * (1.0 - config.learning_rate * config.weight_decay)
    - config.learning_rate * update;
}
`;
export const ADAMW_RESIDENT_SHADER = /* wgsl */ `
struct Config {
  length: u32,
  step: u32,
  learning_rate: f32,
  beta1: f32,
  beta2: f32,
  epsilon: f32,
  weight_decay: f32,
  clip_scale: f32,
};
@group(0) @binding(0) var<storage, read_write> parameters: array<f32>;
@group(0) @binding(1) var<storage, read> gradients: array<f32>;
@group(0) @binding(2) var<storage, read_write> first_moment: array<f32>;
@group(0) @binding(3) var<storage, read_write> second_moment: array<f32>;
@group(0) @binding(4) var<uniform> config: Config;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= config.length) { return; }
  let gradient = gradients[index] * config.clip_scale;
  let first = config.beta1 * first_moment[index] + (1.0 - config.beta1) * gradient;
  let second = config.beta2 * second_moment[index] + (1.0 - config.beta2) * gradient * gradient;
  let first_correction = 1.0 - pow(config.beta1, f32(config.step));
  let second_correction = 1.0 - pow(config.beta2, f32(config.step));
  let first_hat = first / first_correction;
  let second_hat = second / second_correction;
  let update = first_hat / (sqrt(second_hat) + config.epsilon);
  parameters[index] = parameters[index] * (1.0 - config.learning_rate * config.weight_decay)
    - config.learning_rate * update;
  first_moment[index] = first;
  second_moment[index] = second;
}
`;

/** Produces one squared-gradient partial sum per workgroup. */
export const GRADIENT_NORM_PARTIAL_SHADER = /* wgsl */ `
struct Config {
  length: u32,
  partial_offset: u32,
  _pad0: u32,
  _pad1: u32,
};
@group(0) @binding(0) var<storage, read> gradients: array<f32>;
@group(0) @binding(1) var<storage, read_write> partials: array<f32>;
@group(0) @binding(2) var<uniform> config: Config;
var<workgroup> sums: array<f32, 256>;
@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) group_id: vec3<u32>,
  @builtin(local_invocation_id) local: vec3<u32>,
) {
  let index = group_id.x * 256u + local.x;
  var squared = 0.0;
  if (index < config.length) {
    let value = gradients[index];
    squared = value * value;
  }
  sums[local.x] = squared;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (local.x < stride) {
      sums[local.x] = sums[local.x] + sums[local.x + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (local.x == 0u) {
    partials[config.partial_offset + group_id.x] = sums[0];
  }
}
`;

/** Reduces all partial sums to one squared global norm. */
export const GRADIENT_NORM_REDUCE_SHADER = /* wgsl */ `
struct Config {
  length: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<storage, read> partials: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> config: Config;
var<workgroup> sums: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) local: vec3<u32>) {
  var total = 0.0;
  var index = local.x;
  loop {
    if (index >= config.length) { break; }
    total = total + partials[index];
    index = index + 256u;
  }
  sums[local.x] = total;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (local.x < stride) {
      sums[local.x] = sums[local.x] + sums[local.x + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (local.x == 0u) { output[0] = sums[0]; }
}
`;
