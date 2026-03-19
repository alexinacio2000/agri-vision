fn calculo(valores: &Vec<f32>) -> f32{
    let r = valores[0];
    let g = valores[1];
    let b = valores[2];
    2.0 * g - r - b
}
fn main() {
    let pixel = vec![0.2_f32, 0.6_f32, 0.1_f32];
    let exg = calculo(&pixel);
    println!("EXG: {:.3}", exg)
}
