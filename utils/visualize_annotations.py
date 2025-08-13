import os
import json
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Polygon

# 경로 설정 - 01_가공식품만 처리 (상위 디렉토리 기준)
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DATA_DIR = os.path.join(base_dir, 'DATA/01.원천데이터/01_입고물품/01_가공식품')
LABEL_DATA_DIR = os.path.join(base_dir, 'DATA/02.라벨링데이터/01_입고물품/01_가공식품')
OUTPUT_DIR = os.path.join(base_dir, '시각화결과')

# 출력 폴더 생성
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"📁 원천 데이터: {SOURCE_DATA_DIR}")
print(f"📁 라벨 데이터: {LABEL_DATA_DIR}")
print(f"📁 출력 폴더: {OUTPUT_DIR}")

def load_json_data(json_path):
    """JSON 파일 로드"""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def find_corresponding_image(image_name, source_dir):
    """원천데이터에서 해당 이미지 찾기"""
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if file == image_name:
                return os.path.join(root, file)
    return None

def visualize_annotations(image_path, annotations, output_path):
    """이미지에 bbox와 segmentation 시각화"""
    # 이미지 로드
    image = cv2.imread(image_path)
    if image is None:
        print(f"이미지를 로드할 수 없습니다: {image_path}")
        return
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # matplotlib으로 시각화
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(image)
    
    # 각 annotation에 대해 시각화
    for ann in annotations:
        # bbox 시각화 (빨간색 사각형)
        bbox = ann['bbox']  # [x, y, width, height]
        rect = patches.Rectangle(
            (bbox[0], bbox[1]), bbox[2], bbox[3],
            linewidth=2, edgecolor='red', facecolor='none'
        )
        ax.add_patch(rect)
        
        # segmentation 시각화 (파란색 폴리곤)
        if 'segmentation' in ann and ann['segmentation']:
            for seg in ann['segmentation']:
                if len(seg) >= 6:  # 최소 3개 점 (x,y 쌍)
                    # segmentation 좌표를 (x,y) 쌍으로 변환
                    points = np.array(seg).reshape(-1, 2)
                    polygon = Polygon(points, facecolor='blue', alpha=0.3, edgecolor='blue', linewidth=1)
                    ax.add_patch(polygon)
        
        # product_name이 있으면 텍스트로 표시
        if 'attributes' in ann and 'product_name' in ann['attributes']:
            product_name = ann['attributes']['product_name']
            ax.text(bbox[0], bbox[1] - 10, product_name, 
                   color='white', fontsize=8, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7))
    
    ax.set_title(f'Annotation Visualization: {os.path.basename(image_path)}')
    ax.axis('off')
    
    # 결과 저장
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

def process_all_annotations():
    """01_가공식품 폴더의 모든 라벨링 데이터를 처리하여 시각화"""
    # 경로 존재 확인
    if not os.path.exists(SOURCE_DATA_DIR):
        print(f"❌ 원천 데이터 경로를 찾을 수 없습니다: {SOURCE_DATA_DIR}")
        return
    
    if not os.path.exists(LABEL_DATA_DIR):
        print(f"❌ 라벨 데이터 경로를 찾을 수 없습니다: {LABEL_DATA_DIR}")
        return
    
    processed_count = 0
    error_count = 0
    
    # 라벨링 데이터 폴더를 재귀적으로 탐색
    for root, dirs, files in os.walk(LABEL_DATA_DIR):
        for file in files:
            if file.endswith('.json'):
                json_path = os.path.join(root, file)
                print(f"처리 중: {json_path}")
                
                try:
                    # JSON 데이터 로드
                    data = load_json_data(json_path)
                    
                    # images와 annotations 정보 추출
                    if 'images' in data and 'annotations' in data:
                        for image_info in data['images']:
                            image_name = image_info['file_name']
                            
                            # 해당 이미지의 annotation 찾기
                            image_annotations = []
                            for ann in data['annotations']:
                                if ann['image_id'] == image_info['id']:
                                    image_annotations.append(ann)
                            
                            if image_annotations:
                                # 원천데이터에서 해당 이미지 찾기
                                source_image_path = find_corresponding_image(image_name, SOURCE_DATA_DIR)
                                
                                if source_image_path:
                                    # 출력 파일명 생성
                                    output_filename = f"vis_{os.path.splitext(image_name)[0]}.png"
                                    output_path = os.path.join(OUTPUT_DIR, output_filename)
                                    
                                    # 시각화 실행
                                    visualize_annotations(source_image_path, image_annotations, output_path)
                                    processed_count += 1
                                    print(f"  → 시각화 완료: {output_filename}")
                                else:
                                    print(f"  → 원천 이미지를 찾을 수 없음: {image_name}")
                
                except Exception as e:
                    print(f"  → 오류 발생: {e}")
                    error_count += 1
    
    print(f"\n📊 시각화 완료 결과:")
    print(f"  ✅ 성공: {processed_count}개")
    print(f"  ❌ 실패: {error_count}개")
    print(f"  📁 결과 폴더: {OUTPUT_DIR}")
    
    if processed_count == 0:
        print("⚠️ 처리된 이미지가 없습니다. 데이터 경로와 파일 형식을 확인해주세요.")

if __name__ == "__main__":
    process_all_annotations() 