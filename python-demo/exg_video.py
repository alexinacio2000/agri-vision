import cv2
import numpy as np

def excess_green(frame):
    # normaliza para [0.0, 1.0]
    img = frame.astype(np.float32) / 255.0
    
    r = img[:, :, 2]  # OpenCV usa BGR
    g = img[:, :, 1]
    b = img[:, :, 0]
    
    # calcula ExG
    exg = 2.0 * g - r - b
    exg = np.clip(exg, 0.0, 1.0)
    
    return exg

def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width * 2, height))
    
    print(f"Processing: {width}x{height} @ {fps:.1f}fps")
    
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # calcula ExG
        exg = excess_green(frame)
        
        # threshold: vegetação acima de 0.2
        mask = (exg > 0.2).astype(np.uint8) * 255
        
        # colore a vegetação detectada de verde no frame original
        overlay = frame.copy()
        overlay[mask == 255] = [0, 200, 0]  # verde
        result = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
        
        # adiciona texto
        cv2.putText(result, "ExG Detection", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # ExG em escala de cinza para visualização
        exg_visual = (exg * 255).astype(np.uint8)
        exg_bgr = cv2.cvtColor(exg_visual, cv2.COLOR_GRAY2BGR)
        cv2.putText(exg_bgr, "ExG Index", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # junta os dois lado a lado
        combined = np.hstack([result, exg_bgr])
        out.write(combined)
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"  Processed {frame_count} frames...")
    
    cap.release()
    out.release()
    print(f"Done! Saved to {output_path}")
    print(f"Total frames: {frame_count}")

if __name__ == "__main__":
    process_video("input.mp4", "output_exg.mp4")