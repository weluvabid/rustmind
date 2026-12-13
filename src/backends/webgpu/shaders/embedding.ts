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
