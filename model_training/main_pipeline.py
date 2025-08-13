#!/usr/bin/env python3
"""
물류 공간 탐지 모델 학습 파이프라인 - 축소 버전
"""
import os
import sys

def check_dependencies():
    """필요한 라이브러리 확인"""
    required_packages = ['pandas', 'matplotlib', 'ultralytics']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ 다음 라이브러리가 설치되지 않았습니다: {', '.join(missing_packages)}")
        print("다음 명령어로 설치해주세요:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    print("✅ 모든 필요한 라이브러리가 설치되어 있습니다.")
    return True

# 라이브러리 import
try:
    import pandas as pd
    import matplotlib.pyplot as plt
    from ultralytics import YOLO
except ImportError as e:
    print(f"❌ 라이브러리 import 오류: {e}")
    print("필요한 라이브러리를 설치해주세요.")
    sys.exit(1)

def check_dataset():
    """데이터셋 확인"""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, "processed_all_yolo_dataset/dataset.yaml")
    if not os.path.exists(dataset_path):
        print("❌ 데이터셋을 찾을 수 없습니다.")
        print("먼저 integrated_data_processor.py를 실행해주세요.")
        return False
    print("✅ 데이터셋 확인 완료")
    return True

def train_model():
    """YOLO 모델 학습"""
    print("🤖 YOLO 모델 학습 시작...")
    
    # 모델 초기화 (현재 폴더의 모델 파일 사용)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "yolov8n.pt")
    
    # 모델 파일이 없으면 자동 다운로드
    if not os.path.exists(model_path):
        print("📥 YOLOv8n 모델 다운로드 중...")
        model = YOLO("yolov8n.pt")  # 자동 다운로드
        # 다운로드된 모델을 현재 폴더로 복사
        import shutil
        shutil.copy2(model.ckpt_path, model_path)
    else:
        model = YOLO(model_path)
    
    # 학습 설정
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, "processed_all_yolo_dataset/dataset.yaml")
    project_path = os.path.join(base_dir, "yolo_results")
    
    # Windows 환경에서 GPU 감지 개선
    import subprocess
    try:
        subprocess.run(["nvidia-smi"], capture_output=True, check=True)
        device = "cuda"
    except (subprocess.CalledProcessError, FileNotFoundError):
        device = "cpu"
    
    results = model.train(
        data=dataset_path,
        epochs=10,
        imgsz=640,
        batch=8,
        device=device,
        project=project_path,
        name="logistics_model"
    )
    
    print("✅ 모델 학습 완료!")
    return model

def evaluate_model(model):
    """모델 평가"""
    print("📊 모델 평가 중...")
    
    # 검증 데이터로 평가
    results = model.val()
    
    # 성능 지표 출력
    metrics = results.results_dict
    print(f"mAP50: {metrics.get('metrics/mAP50(B)', 0):.3f}")
    print(f"mAP50-95: {metrics.get('metrics/mAP50-95(B)', 0):.3f}")
    print(f"Precision: {metrics.get('metrics/precision(B)', 0):.3f}")
    print(f"Recall: {metrics.get('metrics/recall(B)', 0):.3f}")
    
    return results

def visualize_training():
    """학습 결과 시각화"""
    print("📈 학습 곡선 생성 중...")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_path = os.path.join(base_dir, "yolo_results/logistics_model/results.csv")
    if not os.path.exists(results_path):
        print("❌ 학습 결과 파일을 찾을 수 없습니다.")
        return
    
    # 결과 로드
    df = pd.read_csv(results_path)
    
    # 그래프 생성
    plt.figure(figsize=(15, 5))
    
    # 손실 그래프
    plt.subplot(1, 3, 1)
    plt.plot(df['epoch'], df['train/box_loss'], label='Train Loss', marker='o')
    plt.plot(df['epoch'], df['val/box_loss'], label='Val Loss', marker='s')
    plt.title('Box Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # mAP 그래프
    plt.subplot(1, 3, 2)
    plt.plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP50', marker='o', color='green')
    plt.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP50-95', marker='s', color='orange')
    plt.title('mAP')
    plt.xlabel('Epoch')
    plt.ylabel('mAP')
    plt.legend()
    plt.grid(True)
    
    # 정확도/재현율 그래프
    plt.subplot(1, 3, 3)
    plt.plot(df['epoch'], df['metrics/precision(B)'], label='Precision', marker='o', color='blue')
    plt.plot(df['epoch'], df['metrics/recall(B)'], label='Recall', marker='s', color='red')
    plt.title('Precision & Recall')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(base_dir, 'training_results.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print("📊 학습 곡선 저장: training_results.png")

def test_model(model):
    """모델 테스트"""
    print("🧪 모델 테스트 중...")
    
    # 샘플 이미지 찾기
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sample_img_path = os.path.join(base_dir, "processed_all_yolo_dataset/test/images")
    if not os.path.exists(sample_img_path):
        print("❌ 샘플 이미지를 찾을 수 없습니다.")
        return
    
    import glob
    sample_images = glob.glob(os.path.join(sample_img_path, "**/*.jpg"), recursive=True)
    sample_images.extend(glob.glob(os.path.join(sample_img_path, "**/*.png"), recursive=True))
    
    if not sample_images:
        print("❌ 샘플 이미지를 찾을 수 없습니다.")
        return
    
    # 첫 번째 이미지로 테스트
    test_image = sample_images[0]
    print(f"테스트 이미지: {os.path.basename(test_image)}")
    
    # 예측 실행
    results = model.predict(test_image, conf=0.5, save=True)
    
    print(f"감지된 객체 수: {len(results[0].boxes)}")
    
    # 결과 출력
    for i, result in enumerate(results):
        if result.boxes is not None:
            boxes = result.boxes
            for j, box in enumerate(boxes):
                conf = box.conf.item()
                cls = box.cls.item()
                print(f"  객체 {j+1}: 클래스 {cls}, 신뢰도 {conf:.3f}")
    
    print("✅ 테스트 완료!")

def main():
    """메인 함수"""
    print("🎯 물류 공간 탐지 모델 학습 파이프라인")
    print("=" * 50)
    
    # 0. 의존성 확인
    if not check_dependencies():
        return
    
    # 1. 데이터셋 확인
    if not check_dataset():
        return
    
    # 2. 모델 학습
    model = train_model()
    if model is None:
        return
    
    # 3. 모델 평가
    eval_results = evaluate_model(model)
    
    # 4. 결과 시각화
    visualize_training()
    
    # 5. 모델 테스트
    test_model(model)
    
    print("\n🎉 모든 작업 완료!")
    print("📁 결과 폴더: yolo_results/logistics_model")
    print("📊 학습 곡선: training_results.png")
    print("📄 모델 파일: yolo_results/logistics_model/weights/best.pt")

if __name__ == "__main__":
    main() 