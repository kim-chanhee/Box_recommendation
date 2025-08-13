#!/usr/bin/env python3
"""
YOLO 모델 학습 - 축소 버전
"""
import os
from ultralytics import YOLO

def train_yolo_model():
    """YOLO 모델 학습"""
    print("🎯 YOLO 모델 학습 시작")
    print("=" * 40)
    
    # 데이터셋 확인
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, "processed_food_yolo_dataset/dataset.yaml")
    if not os.path.exists(dataset_path):
        print("❌ 데이터셋을 찾을 수 없습니다.")
        print("먼저 json_to_yolo_converter.py를 실행해주세요.")
        return None
    
    # 모델 초기화 (현재 폴더의 모델 파일 사용)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "yolov8n.pt")
    
    if not os.path.exists(model_path):
        print(f"❌ 모델 파일을 찾을 수 없습니다: {model_path}")
        return None
    
    model = YOLO(model_path)
    
    # 학습 설정
    print("📊 학습 설정:")
    print("  - 에포크: 10")
    print("  - 이미지 크기: 640")
    print("  - 배치 크기: 8")
    print("  - 디바이스: MPS (가능시) / CPU")
    
    # 학습 실행
    project_path = os.path.join(base_dir, "yolo_results")
    
    results = model.train(
        data=dataset_path,
        epochs=10,
        imgsz=640,
        batch=8,
        device="cuda" if os.system("nvidia-smi > nul 2>&1") == 0 else ("mps" if os.path.exists("/dev/mps") else "cpu"),
        project=project_path,
        name="logistics_model",
        save=True,
        verbose=True
    )
    
    print("✅ 학습 완료!")
    
    # 모델 평가
    print("\n📈 모델 평가 중...")
    val_results = model.val()
    
    # 성능 지표 출력
    metrics = val_results.results_dict
    print(f"mAP50: {metrics.get('metrics/mAP50(B)', 0):.3f}")
    print(f"mAP50-95: {metrics.get('metrics/mAP50-95(B)', 0):.3f}")
    print(f"Precision: {metrics.get('metrics/precision(B)', 0):.3f}")
    print(f"Recall: {metrics.get('metrics/recall(B)', 0):.3f}")
    
    return model

def main():
    """메인 함수"""
    model = train_yolo_model()
    
    if model:
        print("\n🎉 학습 완료!")
        print("📁 결과 폴더: yolo_results/logistics_model")
        print("📄 모델 파일: yolo_results/logistics_model/weights/best.pt")

if __name__ == "__main__":
    main() 