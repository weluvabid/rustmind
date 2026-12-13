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
