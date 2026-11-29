export const MATMUL_SHADER = /* wgsl */ `
struct Dimensions { m: u32, k: u32, n: u32, batch_count: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(workgroup_id) group_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let batch = group_id.z;
  let row = group_id.y * 16u + local_id.y;
  let column = group_id.x * 16u + local_id.x;
  if (batch >= dims.batch_count) { return; }
  let left_batch_offset = batch * dims.m * dims.k;
  let right_batch_offset = batch * dims.k * dims.n;
  let output_batch_offset = batch * dims.m * dims.n;
  var accumulator = 0.0;
  let tile_count = (dims.k + 15u) / 16u;

  for (var tile = 0u; tile < tile_count; tile += 1u) {
    let a_column = tile * 16u + local_id.x;
    let b_row = tile * 16u + local_id.y;
    var a_value = 0.0;
    var b_value = 0.0;
    if (row < dims.m && a_column < dims.k) {
      a_value = a[left_batch_offset + row * dims.k + a_column];
    }
    if (b_row < dims.k && column < dims.n) {
      b_value = b[right_batch_offset + b_row * dims.n + column];
    }
    tile_a[local_id.y * 16u + local_id.x] = a_value;
    tile_b[local_id.y * 16u + local_id.x] = b_value;
    workgroupBarrier();

    for (var inner = 0u; inner < 16u; inner += 1u) {
      accumulator += tile_a[local_id.y * 16u + inner] * tile_b[inner * 16u + local_id.x];
    }

    workgroupBarrier();
  }

  if (row < dims.m && column < dims.n) {
    output[output_batch_offset + row * dims.n + column] = accumulator;
  }
}
`;

export const SOFTMAX_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, width: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dimensions;
var<workgroup> reduction: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) group_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let row = group_id.x;
  let lane = local_id.x;
  if (row >= dims.rows) { return; }
  let offset = row * dims.width;
  var local_maximum = -3.402823e+38;

  for (var column = lane; column < dims.width; column += 256u) {
    local_maximum = max(local_maximum, input[offset + column]);
  }
  reduction[lane] = local_maximum;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      reduction[lane] = max(reduction[lane], reduction[lane + stride]);
    }
    workgroupBarrier();
  }

  let maximum = reduction[0];
  var local_sum = 0.0;

  for (var column = lane; column < dims.width; column += 256u) {
    let value = exp(input[offset + column] - maximum);
    output[offset + column] = value;
    local_sum += value;
  }
  reduction[lane] = local_sum;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      reduction[lane] += reduction[lane + stride];
    }
    workgroupBarrier();
  }

  let denominator = reduction[0];
  for (var column = lane; column < dims.width; column += 256u) {
    output[offset + column] = output[offset + column] / denominator;
  }
}
`;

export const GELU_SHADER = /* wgsl */ `
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
struct Dimensions { length: u32, _pad0: u32, _pad1: u32, _pad2: u32 };
@group(0) @binding(2) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.length) { return; }
  let x = input[index];
  let inner = 0.7978845608 * (x + 0.044715 * x * x * x);
  output[index] = 0.5 * x * (1.0 + tanh(inner));
}
`;

export const LAYER_NORM_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, width: u32, epsilon: f32, _pad: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
var<workgroup> reduction: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) group_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let row = group_id.x;
  let lane = local_id.x;
  if (row >= dims.rows) { return; }
  let offset = row * dims.width;
  var local_sum = 0.0;

  for (var column = lane; column < dims.width; column += 256u) {
    local_sum += input[offset + column];
  }
  reduction[lane] = local_sum;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      reduction[lane] += reduction[lane + stride];
    }
    workgroupBarrier();
  }

  let mean = reduction[0] / f32(dims.width);
  var local_squared_sum = 0.0;

  for (var column = lane; column < dims.width; column += 256u) {
    let centered = input[offset + column] - mean;
    local_squared_sum += centered * centered;
  }
  reduction[lane] = local_squared_sum;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      reduction[lane] += reduction[lane + stride];
    }
    workgroupBarrier();
  }

  let variance = reduction[0] / f32(dims.width);
  let inverse_std = inverseSqrt(variance + dims.epsilon);

  for (var column = lane; column < dims.width; column += 256u) {
    let normalized = (input[offset + column] - mean) * inverse_std;
    output[offset + column] = normalized * gamma[column] + beta[column];
  }
}
`;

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
