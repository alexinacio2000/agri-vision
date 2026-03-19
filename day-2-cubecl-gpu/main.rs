use cubecl::prelude::*;

#[cube(launch)]
fn excess_green_kernel(
    r: &Array<f32>,
    g: &Array<f32>,
    b: &Array<f32>,
    output: &mut Array<f32>,
) {
    let idx = ABSOLUTE_POS;
    if idx < output.len() {
        let exg = 2.0 * g[idx] - r[idx] - b[idx];
        output[idx] = if exg > 1.0_f32 { 1.0_f32.into() } else if exg < 0.0_f32 { 0.0_f32.into() } else { exg };
    }
}

fn main() {
    // usa WGPU em vez de CUDA
    let device = cubecl::wgpu::WgpuDevice::DefaultDevice;
    let client = cubecl::wgpu::WgpuRuntime::client(&device);

    let r_data: Vec<f32> = vec![0.2, 0.5, 0.1, 0.8];
    let g_data: Vec<f32> = vec![0.6, 0.3, 0.8, 0.4];
    let b_data: Vec<f32> = vec![0.1, 0.4, 0.2, 0.3];

    let n = r_data.len();

    let r_gpu = client.create(f32::as_bytes(&r_data));
    let g_gpu = client.create(f32::as_bytes(&g_data));
    let b_gpu = client.create(f32::as_bytes(&b_data));
    let out_gpu = client.empty(n * core::mem::size_of::<f32>());

    unsafe {
        excess_green_kernel::launch::<cubecl::wgpu::WgpuRuntime>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(n as u32, 1, 1),
            ArrayArg::from_raw_parts::<f32>(&r_gpu, n, 1),
            ArrayArg::from_raw_parts::<f32>(&g_gpu, n, 1),
            ArrayArg::from_raw_parts::<f32>(&b_gpu, n, 1),
            ArrayArg::from_raw_parts::<f32>(&out_gpu, n, 1),
        );
    }

    let resultado_bytes = client.read(vec![out_gpu.binding()]);
    let resultado = f32::from_bytes(&resultado_bytes[0]);

    println!("Resultados ExG na GPU:");
    for (i, val) in resultado.iter().enumerate() {
        println!("  Pixel {}: ExG = {:.3}", i, val);
    }
}