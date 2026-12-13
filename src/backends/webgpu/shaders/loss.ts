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
