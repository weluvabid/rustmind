export const MATMUL_SHADER = /* wgsl */ `
struct Dimensions {
  m: u32,
  k: u32,
  n: u32,
  batch_count: u32,
  right_row_stride: u32,
  right_batch_stride: u32,
};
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
  let right_batch_offset = batch * dims.right_batch_stride;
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
      b_value = b[right_batch_offset + b_row * dims.right_row_stride + column];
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


export const ADD_SHADER = /* wgsl */ `
struct Dimensions { length: u32, _pad0: u32, _pad1: u32, _pad2: u32 };
@group(0) @binding(0) var<storage, read> left: array<f32>;
@group(0) @binding(1) var<storage, read> right: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.length) { return; }
  output[index] = left[index] + right[index];
}
`;

export const BIAS_ADD_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, width: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.rows * dims.width) { return; }
  output[index] = input[index] + bias[index % dims.width];
}
`;

export const SCALE_SHADER = /* wgsl */ `
struct Dimensions { length: u32, factor: f32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.length) { return; }
  output[index] = input[index] * dims.factor;
}
`;

export const KV_APPEND_SHADER = /* wgsl */ `
struct Dimensions {
  position: u32,
  d_model: u32,
  heads: u32,
  head_dimension: u32,
  capacity: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> query: array<f32>;
@group(0) @binding(2) var<storage, read_write> key_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> value_cache: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.d_model) { return; }
  let head = index / dims.head_dimension;
  let dimension = index % dims.head_dimension;
  let key_offset = (head * dims.head_dimension + dimension) * dims.capacity + dims.position;
  let value_offset = (head * dims.capacity + dims.position) * dims.head_dimension + dimension;
  query[index] = qkv[index];
  key_cache[key_offset] = qkv[dims.d_model + index];
  value_cache[value_offset] = qkv[2u * dims.d_model + index];
}
`;


export const EMBEDDING_SHADER = /* wgsl */ `
struct Dimensions {
  token_id: u32,
  position: u32,
  vocab_size: u32,
  context_length: u32,
  d_model: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<storage, read> token_embedding: array<f32>;
@group(0) @binding(1) var<storage, read> position_embedding: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.d_model) { return; }
  output[index] = token_embedding[dims.token_id * dims.d_model + index]
    + position_embedding[dims.position * dims.d_model + index];
}
`;

export const EMBEDDING_SEQUENCE_SHADER = /* wgsl */ `
struct Dimensions { sequence_length: u32, vocab_size: u32, context_length: u32, d_model: u32 };
@group(0) @binding(0) var<storage, read> token_embedding: array<f32>;
@group(0) @binding(1) var<storage, read> position_embedding: array<f32>;
@group(0) @binding(2) var<storage, read> token_ids: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let total = dims.sequence_length * dims.d_model;
  if (index >= total) { return; }
  let token_position = index / dims.d_model;
  let dimension = index % dims.d_model;
  let token_id = u32(token_ids[token_position]);
  output[index] = token_embedding[token_id * dims.d_model + dimension]
    + position_embedding[token_position * dims.d_model + dimension];
}
`;

export const KV_PREFILL_SHADER = /* wgsl */ `
struct Dimensions {
  sequence_length: u32,
  d_model: u32,
  heads: u32,
  head_dimension: u32,
  capacity: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> query: array<f32>;
@group(0) @binding(2) var<storage, read_write> key_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> value_cache: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.sequence_length * dims.d_model) { return; }
  let token_position = index / dims.d_model;
  let model_dimension = index % dims.d_model;
  let head = model_dimension / dims.head_dimension;
  let dimension = model_dimension % dims.head_dimension;
  let query_offset = (head * dims.sequence_length + token_position) * dims.head_dimension + dimension;
  let key_offset = (head * dims.head_dimension + dimension) * dims.capacity + token_position;
  let value_offset = (head * dims.capacity + token_position) * dims.head_dimension + dimension;
  let qkv_offset = token_position * dims.d_model * 3 + model_dimension;
  query[query_offset] = qkv[qkv_offset];
  key_cache[key_offset] = qkv[qkv_offset + dims.d_model];
  value_cache[value_offset] = qkv[qkv_offset + 2u * dims.d_model];
}
`;

export const CAUSAL_SOFTMAX_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, width: u32, sequence_length: u32, _pad0: u32 };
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
  let query_position = row % dims.sequence_length;
  let offset = row * dims.width;
  var local_maximum = -3.402823e+38;
  for (var column = lane; column < dims.width; column += 256u) {
    if (column <= query_position) {
      local_maximum = max(local_maximum, input[offset + column]);
    }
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
    if (column <= query_position) {
      let value = exp(input[offset + column] - maximum);
      output[offset + column] = value;
      local_sum += value;
    } else {
      output[offset + column] = 0.0;
    }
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
    if (column <= query_position) {
      output[offset + column] /= denominator;
    }
  }
}
`;

export const MERGE_HEADS_SHADER = /* wgsl */ `
struct Dimensions { sequence_length: u32, heads: u32, head_dimension: u32, d_model: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.sequence_length * dims.d_model) { return; }
  let token_position = index / dims.d_model;
  let model_dimension = index % dims.d_model;
  let head = model_dimension / dims.head_dimension;
  let dimension = model_dimension % dims.head_dimension;
  let source = (head * dims.sequence_length + token_position) * dims.head_dimension + dimension;
  output[index] = input[source];
}
`;

export const LAST_ROW_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, width: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.width) { return; }
  output[index] = input[(dims.rows - 1u) * dims.width + index];
}
`;

export const TRANSPOSE_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, columns: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let length = dims.rows * dims.columns;
  if (index >= length) { return; }
  let row = index / dims.columns;
  let column = index % dims.columns;
  output[column * dims.rows + row] = input[index];
}
`;

export const MULTIPLY_SHADER = /* wgsl */ `
struct Dimensions { length: u32, _pad0: u32, _pad1: u32, _pad2: u32 };
@group(0) @binding(0) var<storage, read> left: array<f32>;
@group(0) @binding(1) var<storage, read> right: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.length) { return; }
  output[index] = left[index] * right[index];
}
`;

export const SUM_SHADER = /* wgsl */ `
struct Dimensions { length: u32, _pad0: u32, _pad1: u32, _pad2: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dimensions;
@compute @workgroup_size(1)
fn main() {
  var total = 0.0;
  for (var index = 0u; index < dims.length; index += 1u) {
    total += input[index];
  }
  output[0] = total;
}
`;

export const BROADCAST_SCALAR_SHADER = /* wgsl */ `
struct Dimensions { length: u32, _pad0: u32, _pad1: u32, _pad2: u32 };
@group(0) @binding(0) var<storage, read> scalar: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= dims.length) { return; }
  output[index] = scalar[0];
}
`;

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

export const EMBEDDING_SEQUENCE_BATCH_SHADER = /* wgsl */ `
struct Dimensions {
  batch_size: u32,
  sequence_length: u32,
  vocab_size: u32,
  context_length: u32,
  d_model: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<storage, read> token_embedding: array<f32>;
@group(0) @binding(1) var<storage, read> position_embedding: array<f32>;
@group(0) @binding(2) var<storage, read> token_ids: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let total = dims.batch_size * dims.sequence_length * dims.d_model;
  if (index >= total) { return; }
  let token_position = index / dims.d_model;
  let sequence_position = token_position % dims.sequence_length;
  let dimension = index % dims.d_model;
  let token_id = u32(token_ids[token_position]);
  output[index] = token_embedding[token_id * dims.d_model + dimension]
    + position_embedding[sequence_position * dims.d_model + dimension];
}
`;

export const EMBEDDING_BACKWARD_SHADER = /* wgsl */ `
struct Dimensions {
  batch_size: u32,
  sequence_length: u32,
  vocab_size: u32,
  context_length: u32,
  d_model: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<storage, read> token_ids: array<f32>;
@group(0) @binding(1) var<storage, read> upstream: array<f32>;
@group(0) @binding(2) var<storage, read_write> token_gradient: array<f32>;
@group(0) @binding(3) var<storage, read_write> position_gradient: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let token_count = dims.vocab_size * dims.d_model;
  let position_count = dims.context_length * dims.d_model;
  let total = max(token_count, position_count);

  if (index < token_count) {
    let token_id = index / dims.d_model;
    let dimension = index % dims.d_model;
    var sum = 0.0;
    let positions = dims.batch_size * dims.sequence_length;
    for (var position = 0u; position < positions; position += 1u) {
      if (u32(token_ids[position]) == token_id) {
        sum += upstream[position * dims.d_model + dimension];
      }
    }
    token_gradient[index] = sum;
  }

  if (index < position_count) {
    let position_id = index / dims.d_model;
    let dimension = index % dims.d_model;
    var sum = 0.0;
    if (position_id < dims.sequence_length) {
      for (var batch = 0u; batch < dims.batch_size; batch += 1u) {
        let row = batch * dims.sequence_length + position_id;
        sum += upstream[row * dims.d_model + dimension];
      }
    }
    position_gradient[index] = sum;
  }
}
`;

export const QKV_SPLIT_SHADER = /* wgsl */ `
struct Dimensions {
  batch_size: u32,
  sequence_length: u32,
  d_model: u32,
  heads: u32,
  head_dimension: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> query: array<f32>;
@group(0) @binding(2) var<storage, read_write> key_transposed: array<f32>;
@group(0) @binding(3) var<storage, read_write> value: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let total = dims.batch_size * dims.heads * dims.sequence_length * dims.head_dimension;
  if (index >= total) { return; }

  let sequence_index = index / dims.head_dimension;
  let dimension = index % dims.head_dimension;
  let sequence_position = sequence_index % dims.sequence_length;
  let batch_head = sequence_index / dims.sequence_length;
  let batch = batch_head / dims.heads;
  let head = batch_head % dims.heads;
  let row = batch * dims.sequence_length + sequence_position;
  let feature = head * dims.head_dimension + dimension;
  let source = row * (3u * dims.d_model);

  query[index] = input[source + feature];
  value[index] = input[source + 2u * dims.d_model + feature];

  let key_index = batch_head * dims.head_dimension * dims.sequence_length
    + dimension * dims.sequence_length + sequence_position;
  key_transposed[key_index] = input[source + dims.d_model + feature];
}
`;

export const ATTENTION_MERGE_HEADS_SHADER = /* wgsl */ `
struct Dimensions {
  batch_size: u32,
  sequence_length: u32,
  d_model: u32,
  heads: u32,
  head_dimension: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<storage, read> heads_input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let total = dims.batch_size * dims.sequence_length * dims.d_model;
  if (index >= total) { return; }
  let row = index / dims.d_model;
  let feature = index % dims.d_model;
  let batch = row / dims.sequence_length;
  let sequence_position = row % dims.sequence_length;
  let head = feature / dims.head_dimension;
  let dimension = feature % dims.head_dimension;
  let batch_head = batch * dims.heads + head;
  let source = (batch_head * dims.sequence_length + sequence_position) * dims.head_dimension + dimension;
  output[index] = heads_input[source];
}
`;

export const ATTENTION_SPLIT_GRADIENT_SHADER = /* wgsl */ `
struct Dimensions {
  batch_size: u32,
  sequence_length: u32,
  d_model: u32,
  heads: u32,
  head_dimension: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<storage, read> upstream: array<f32>;
@group(0) @binding(1) var<storage, read_write> heads_gradient: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let total = dims.batch_size * dims.heads * dims.sequence_length * dims.head_dimension;
  if (index >= total) { return; }
  let sequence_index = index / dims.head_dimension;
  let dimension = index % dims.head_dimension;
  let sequence_position = sequence_index % dims.sequence_length;
  let batch_head = sequence_index / dims.sequence_length;
  let batch = batch_head / dims.heads;
  let head = batch_head % dims.heads;
  let row = batch * dims.sequence_length + sequence_position;
  let feature = head * dims.head_dimension + dimension;
  heads_gradient[index] = upstream[row * dims.d_model + feature];
}
`;

export const QKV_GRADIENT_MERGE_SHADER = /* wgsl */ `
struct Dimensions {
  batch_size: u32,
  sequence_length: u32,
  d_model: u32,
  heads: u32,
  head_dimension: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<storage, read> query_gradient: array<f32>;
@group(0) @binding(1) var<storage, read> key_gradient: array<f32>;
@group(0) @binding(2) var<storage, read> value_gradient: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let total = dims.batch_size * dims.sequence_length * 3u * dims.d_model;
  if (index >= total) { return; }

  let row = index / (3u * dims.d_model);
  let feature = index % (3u * dims.d_model);
  let batch = row / dims.sequence_length;
  let sequence_position = row % dims.sequence_length;
  var head = 0u;
  var dimension = 0u;
  var batch_head = 0u;
  var source = 0u;

  if (feature < dims.d_model) {
    head = feature / dims.head_dimension;
    dimension = feature % dims.head_dimension;
    batch_head = batch * dims.heads + head;
    source = (batch_head * dims.sequence_length + sequence_position) * dims.head_dimension + dimension;
    output[index] = query_gradient[source];
  } else if (feature < 2u * dims.d_model) {
    let key_feature = feature - dims.d_model;
    head = key_feature / dims.head_dimension;
    dimension = key_feature % dims.head_dimension;
    batch_head = batch * dims.heads + head;
    source = (batch_head * dims.head_dimension + dimension) * dims.sequence_length + sequence_position;
    output[index] = key_gradient[source];
  } else {
    let value_feature = feature - 2u * dims.d_model;
    head = value_feature / dims.head_dimension;
    dimension = value_feature % dims.head_dimension;
    batch_head = batch * dims.heads + head;
    source = (batch_head * dims.sequence_length + sequence_position) * dims.head_dimension + dimension;
    output[index] = value_gradient[source];
  }
}
`;

export const BATCHED_MATMUL_BACKWARD_SHADER = /* wgsl */ `
struct Dimensions {
  batch_count: u32,
  rows: u32,
  inner: u32,
  columns: u32,
};
@group(0) @binding(0) var<storage, read> left: array<f32>;
@group(0) @binding(1) var<storage, read> right: array<f32>;
@group(0) @binding(2) var<storage, read> upstream: array<f32>;
@group(0) @binding(3) var<storage, read_write> left_gradient: array<f32>;
@group(0) @binding(4) var<storage, read_write> right_gradient: array<f32>;
@group(0) @binding(5) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let left_size = dims.batch_count * dims.rows * dims.inner;
  let right_size = dims.batch_count * dims.inner * dims.columns;
  let total = max(left_size, right_size);

  if (index < left_size) {
    let batch = index / (dims.rows * dims.inner);
    let within = index % (dims.rows * dims.inner);
    let row = within / dims.inner;
    let inner_index = within % dims.inner;
    var sum = 0.0;
    for (var column = 0u; column < dims.columns; column += 1u) {
      let upstream_index = batch * dims.rows * dims.columns + row * dims.columns + column;
      let right_index = batch * dims.inner * dims.columns + inner_index * dims.columns + column;
      sum += upstream[upstream_index] * right[right_index];
    }
    left_gradient[index] = sum;
  }

  if (index < right_size) {
    let batch = index / (dims.inner * dims.columns);
    let within = index % (dims.inner * dims.columns);
    let inner_index = within / dims.columns;
    let column = within % dims.columns;
    var sum = 0.0;
    for (var row = 0u; row < dims.rows; row += 1u) {
      let left_index = batch * dims.rows * dims.inner + row * dims.inner + inner_index;
      let upstream_index = batch * dims.rows * dims.columns + row * dims.columns + column;
      sum += left[left_index] * upstream[upstream_index];
    }
    right_gradient[index] = sum;
  }
}
`;

export const CROSS_ENTROPY_FORWARD_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, vocabulary: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read_write> probabilities: array<f32>;
@group(0) @binding(3) var<storage, read_write> row_losses: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= dims.rows) { return; }
  let offset = row * dims.vocabulary;
  var maximum = -3.402823e+38;
  for (var column = 0u; column < dims.vocabulary; column += 1u) {
    maximum = max(maximum, logits[offset + column]);
  }
  var denominator = 0.0;
  for (var column = 0u; column < dims.vocabulary; column += 1u) {
    denominator += exp(logits[offset + column] - maximum);
  }
  let log_normalizer = maximum + log(denominator);
  let target_index = u32(targets[row]);
  row_losses[row] = log_normalizer - logits[offset + target_index];
  for (var column = 0u; column < dims.vocabulary; column += 1u) {
    probabilities[offset + column] = exp(logits[offset + column] - maximum) / denominator;
  }
}
`;

export const CROSS_ENTROPY_BACKWARD_SHADER = /* wgsl */ `
struct Dimensions { rows: u32, vocabulary: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> probabilities: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read> upstream: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let total = dims.rows * dims.vocabulary;
  if (index >= total) { return; }
  let row = index / dims.vocabulary;
  let column = index % dims.vocabulary;
  let target_index = u32(targets[row]);
  let one_hot = select(0.0, 1.0, column == target_index);
  output[index] = (probabilities[index] - one_hot) * upstream[row];
}
`;

/** Updates resident parameters and AdamW moments from resident gradients. */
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
