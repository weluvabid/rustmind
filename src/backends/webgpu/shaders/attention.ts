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
