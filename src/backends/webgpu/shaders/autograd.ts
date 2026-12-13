export const GELU_BACKWARD_SHADER = /* wgsl */ `
struct Dimensions { length: u32, _pad0: u32, _pad1: u32, _pad2: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> upstream: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.length) { return; }
  let x = input[index];
  let coefficient = 0.7978845608;
  let cubic = x + 0.044715 * x * x * x;
  let inner = coefficient * cubic;
  let tangent = tanh(inner);
  let derivative = 0.5 * (1.0 + tangent)
    + 0.5 * x * (1.0 - tangent * tangent) * coefficient * (1.0 + 3.0 * 0.044715 * x * x);
  output[index] = upstream[index] * derivative;
}
`;
export const SOFTMAX_BACKWARD_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, width: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> output: array<f32>;
@group(0) @binding(1) var<storage, read> upstream: array<f32>;
@group(0) @binding(2) var<storage, read_write> gradient: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;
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
  var partial = 0.0;
  for (var column = lane; column < dims.width; column += 256u) {
    partial += output[offset + column] * upstream[offset + column];
  }
  reduction[lane] = partial;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride /= 2u) {
    if (lane < stride) { reduction[lane] += reduction[lane + stride]; }
    workgroupBarrier();
  }
  let dot = reduction[0];
  for (var column = lane; column < dims.width; column += 256u) {
    let index = offset + column;
    gradient[index] = output[index] * (upstream[index] - dot);
  }
}
`;
export const LAYER_NORM_BACKWARD_INPUT_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, width: u32, epsilon: f32, _pad: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> upstream: array<f32>;
@group(0) @binding(3) var<storage, read_write> gradient: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
var<workgroup> reduction: array<f32, 256>;
var<workgroup> reduction_normalized: array<f32, 256>;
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
    if (lane < stride) { reduction[lane] += reduction[lane + stride]; }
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
    if (lane < stride) { reduction[lane] += reduction[lane + stride]; }
    workgroupBarrier();
  }
  let inverse_std = inverseSqrt(reduction[0] / f32(dims.width) + dims.epsilon);
  var local_gradient_sum = 0.0;
  var local_normalized_sum = 0.0;
  for (var column = lane; column < dims.width; column += 256u) {
    let normalized = (input[offset + column] - mean) * inverse_std;
    let scaled = upstream[offset + column] * gamma[column];
    local_gradient_sum += scaled;
    local_normalized_sum += scaled * normalized;
  }
  reduction[lane] = local_gradient_sum;
  reduction_normalized[lane] = local_normalized_sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      reduction[lane] += reduction[lane + stride];
      reduction_normalized[lane] += reduction_normalized[lane + stride];
    }
    workgroupBarrier();
  }
  let gradient_sum = reduction[0];
  let normalized_sum = reduction_normalized[0];
  for (var column = lane; column < dims.width; column += 256u) {
    let index = offset + column;
    let normalized = (input[index] - mean) * inverse_std;
    let scaled = upstream[index] * gamma[column];
    gradient[index] = inverse_std / f32(dims.width)
      * (f32(dims.width) * scaled - gradient_sum - normalized * normalized_sum);
  }
}
`;
export const LAYER_NORM_BACKWARD_PARAMETERS_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, width: u32, epsilon: f32, _pad: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> upstream: array<f32>;
@group(0) @binding(2) var<storage, read_write> gamma_gradient: array<f32>;
@group(0) @binding(3) var<storage, read_write> beta_gradient: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let column = gid.x;
  if (column >= dims.width) { return; }
  var gamma_sum = 0.0;
  var beta_sum = 0.0;
  for (var row = 0u; row < dims.rows; row += 1u) {
    let offset = row * dims.width;
    var mean = 0.0;
    for (var feature = 0u; feature < dims.width; feature += 1u) {
      mean += input[offset + feature];
    }
    mean /= f32(dims.width);
    var variance = 0.0;
    for (var feature = 0u; feature < dims.width; feature += 1u) {
      let centered = input[offset + feature] - mean;
      variance += centered * centered;
    }
    variance /= f32(dims.width);
    let normalized = (input[offset + column] - mean) * inverseSqrt(variance + dims.epsilon);
    let value = upstream[offset + column];
    gamma_sum += value * normalized;
    beta_sum += value;
  }
  gamma_gradient[column] = gamma_sum;
  beta_gradient[column] = beta_sum;
}
`;
export const BIAS_ADD_BACKWARD_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, width: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> upstream: array<f32>;
@group(0) @binding(1) var<storage, read_write> bias_gradient: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let column = gid.x;
  if (column >= dims.width) { return; }
  var total = 0.0;
  for (var row = 0u; row < dims.rows; row += 1u) {
    total += upstream[row * dims.width + column];
  }
  bias_gradient[column] = total;
}
`;
