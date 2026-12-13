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
