#!/usr/bin/env python3
"""
통합 데이터 처리기 - YOLO 데이터셋 생성 및 JSON→YOLO 변환
이미지 수집, 라벨 매칭, YOLO 형식 변환을 한 번에 처리
"""
import os
import json
import shutil
import random
import glob
from collections import defaultdict
# 이미지 라이브러리 없이 작동하도록 수정

class IntegratedDataProcessor:
    def __init__(self):
        """초기화"""
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.image_base = os.path.join(self.base_dir, "DATA/01.원천데이터/01_입고물품")
        self.label_base = os.path.join(self.base_dir, "DATA/02.라벨링데이터/01_입고물품")
        self.output_dir = os.path.join(self.base_dir, "processed_all_yolo_dataset")
        
        # 선택된 카테고리만 정의
        self.categories = [
            "01_가공식품",
            "05_의약품,의료기기",
            "07_디지털,가전",
            "08_가구,인테리어",
            "09_의류"
        ]
        
        print(f"📁 프로젝트 루트: {self.base_dir}")
        print(f"📁 이미지 기본 경로: {self.image_base}")
        print(f"📁 라벨 기본 경로: {self.label_base}")
        print(f"📁 출력 경로: {self.output_dir}")
        print(f"📊 처리할 카테고리: {len(self.categories)}개")
    
    def extract_product_code(self, filename):
        """파일명에서 상품코드 추출"""
        try:
            parts = filename.replace('vis_', '').replace('.png', '').replace('.jpg', '').replace('.jpeg', '').split('_')
            if len(parts) >= 2:
                return f"{parts[0]}_{parts[1]}"
            else:
                print(f"⚠️ 상품코드 추출 실패: {filename}")
                return None
        except Exception as e:
            print(f"❌ 상품코드 추출 오류 {filename}: {e}")
            return None
    
    def validate_bbox(self, bbox, img_width, img_height):
        """bbox 유효성 검증"""
        if len(bbox) != 4:
            return False
        
        x, y, width, height = bbox
        
        # 음수 값 확인
        if any(val < 0 for val in bbox):
            return False
        
        # 이미지 경계 확인
        if x + width > img_width or y + height > img_height:
            return False
        
        # 최소 크기 확인 (10픽셀 이상)
        if width < 10 or height < 10:
            return False
        
        return True
    
    def convert_bbox_to_yolo(self, bbox, img_width, img_height):
        """bbox를 YOLO 형식으로 변환"""
        if not self.validate_bbox(bbox, img_width, img_height):
            return None
        
        x, y, width, height = bbox
        
        # 중심점 계산
        center_x = x + width / 2
        center_y = y + height / 2
        
        # 정규화 (0~1 범위)
        center_x_norm = center_x / img_width
        center_y_norm = center_y / img_height
        width_norm = width / img_width
        height_norm = height / img_height
        
        # 범위 확인
        if not all(0 <= val <= 1 for val in [center_x_norm, center_y_norm, width_norm, height_norm]):
            return None
        
        return [center_x_norm, center_y_norm, width_norm, height_norm]
    
    def find_matching_label(self, image_file):
        """이미지 파일에 대응하는 JSON 라벨 파일 찾기 (기존 메서드 - 호환성 유지)"""
        filename = os.path.basename(image_file)
        base_name = filename.replace('vis_', '').replace('.png', '').replace('.jpg', '').replace('.jpeg', '')
        json_filename = f"{base_name}.json"
        
        # 라벨 디렉토리에서 JSON 파일 찾기
        for root, dirs, files in os.walk(self.label_root):
            if json_filename in files:
                return os.path.join(root, json_filename)
        
        return None
    
    def find_matching_label_in_category(self, image_file, label_root):
        """특정 카테고리 내에서 이미지 파일에 대응하는 JSON 라벨 파일 찾기"""
        filename = os.path.basename(image_file)
        base_name = filename.replace('vis_', '').replace('.png', '').replace('.jpg', '').replace('.jpeg', '')
        json_filename = f"{base_name}.json"
        
        # 지정된 라벨 디렉토리에서 JSON 파일 찾기
        for root, dirs, files in os.walk(label_root):
            if json_filename in files:
                return os.path.join(root, json_filename)
        
        return None
    
    def load_and_validate_label(self, label_path, image_path):
        """라벨 파일 로드 및 검증"""
        try:
            # JSON 파일 로드
            with open(label_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if "annotations" not in data or len(data["annotations"]) == 0:
                return None
            
            annotation = data["annotations"][0]
            bbox = annotation.get("bbox", [])
            
            if len(bbox) != 4:
                return None
            
            # JSON에서 이미지 크기 확인
            if "images" in data and len(data["images"]) > 0:
                image_info = data["images"][0]
                img_width = image_info.get("width", 1920)  # 기본값
                img_height = image_info.get("height", 1080)  # 기본값
            else:
                # 기본 이미지 크기 (일반적인 크기)
                img_width, img_height = 1920, 1080
                print(f"⚠️ 이미지 크기 정보 없음, 기본값 사용: {label_path}")
            
            # bbox를 YOLO 형식으로 변환
            yolo_bbox = self.convert_bbox_to_yolo(bbox, img_width, img_height)
            if yolo_bbox is None:
                print(f"⚠️ bbox 검증 실패: {label_path}")
                return None
            
            return yolo_bbox
            
        except Exception as e:
            print(f"❌ 라벨 로드 오류 {label_path}: {e}")
            return None
    
    def collect_valid_data(self):
        """유효한 이미지-라벨 쌍 수집 (상품별로 그룹화)"""
        print("🔍 유효한 데이터 수집 중...")
        
        # 상품별로 그룹화할 딕셔너리
        products_data = defaultdict(list)
        total_images = 0
        
        # 각 카테고리별로 처리
        for category in self.categories:
            print(f"\n📂 카테고리 처리 중: {category}")
            
            image_root = os.path.join(self.image_base, category)
            label_root = os.path.join(self.label_base, category)
            
            # 경로 존재 확인
            if not os.path.exists(image_root):
                print(f"⚠️ 이미지 경로 없음: {image_root}")
                continue
            
            if not os.path.exists(label_root):
                print(f"⚠️ 라벨 경로 없음: {label_root}")
                continue
            
            # 현재 카테고리의 모든 이미지 파일 찾기
            image_files = glob.glob(os.path.join(image_root, "**/*.jpg"), recursive=True)
            image_files.extend(glob.glob(os.path.join(image_root, "**/*.png"), recursive=True))
            image_files.extend(glob.glob(os.path.join(image_root, "**/*.jpeg"), recursive=True))
            
            print(f"  📸 이미지 파일: {len(image_files)}개")
            category_valid_count = 0
            
            # 상품별로 그룹화
            category_products = defaultdict(list)
            
            for image_file in image_files:
                # 상품코드 추출
                filename = os.path.basename(image_file)
                product_code = self.extract_product_code(filename)
                
                if not product_code:
                    continue
                
                # 대응하는 라벨 파일 찾기
                label_file = self.find_matching_label_in_category(image_file, label_root)
                if not label_file:
                    continue
                
                # 라벨 유효성 검증 및 YOLO 변환
                yolo_bbox = self.load_and_validate_label(label_file, image_file)
                if yolo_bbox is None:
                    continue
                
                # 상품별로 데이터 추가
                data_item = {
                    'image_path': image_file,
                    'label_path': label_file,
                    'yolo_bbox': yolo_bbox,
                    'product_code': product_code,
                    'category': category,
                    'filename': filename
                }
                
                category_products[product_code].append(data_item)
                category_valid_count += 1
            
            # 카테고리별 상품 정보 출력
            print(f"  ✅ 유효한 데이터: {category_valid_count}개")
            print(f"  📦 상품 수: {len(category_products)}개")
            
            # 전체 상품 데이터에 추가
            for product_code, items in category_products.items():
                products_data[product_code].extend(items)
            
            total_images += len(image_files)
        
        # 상품별 통계 출력
        print(f"\n📊 전체 요약:")
        print(f"  📸 총 이미지 파일: {total_images}개")
        print(f"  📦 총 상품 수: {len(products_data)}개")
        
        # 상품별 이미지 수 통계
        product_image_counts = {code: len(items) for code, items in products_data.items()}
        avg_images_per_product = sum(product_image_counts.values()) / len(product_image_counts) if product_image_counts else 0
        
        print(f"  📊 상품당 평균 이미지 수: {avg_images_per_product:.1f}개")
        print(f"  📊 최소 이미지 수: {min(product_image_counts.values()) if product_image_counts else 0}개")
        print(f"  📊 최대 이미지 수: {max(product_image_counts.values()) if product_image_counts else 0}개")
        
        # 상품별 상세 정보 (처음 5개만)
        print(f"\n📋 상품별 상세 정보 (처음 5개):")
        for i, (product_code, items) in enumerate(list(products_data.items())[:5]):
            print(f"  {i+1}. {product_code}: {len(items)}개 이미지")
        
        # 플랫 리스트로 변환 (기존 호환성 유지)
        valid_data = []
        for items in products_data.values():
            valid_data.extend(items)
        
        return valid_data, products_data
    
    def create_dataset_structure(self):
        """데이터셋 디렉토리 구조 생성"""
        print("📁 데이터셋 구조 생성 중...")
        
        # 기존 데이터셋 삭제
        if os.path.exists(self.output_dir):
            shutil.rmtree(self.output_dir)
        
        # 새 디렉토리 생성
        directories = [
            os.path.join(self.output_dir, "train", "images"),
            os.path.join(self.output_dir, "train", "labels"),
            os.path.join(self.output_dir, "test", "images"),
            os.path.join(self.output_dir, "test", "labels")
        ]
        
        for dir_path in directories:
            os.makedirs(dir_path, exist_ok=True)
        
        print("✅ 디렉토리 구조 생성 완료")
    
    def split_and_copy_data(self, valid_data):
        """데이터 분할 및 복사 (기존 메서드 - 호환성 유지)"""
        print("📊 데이터 분할 및 복사 중...")
        
        # 상품별로 그룹화
        products = defaultdict(list)
        for data in valid_data:
            products[data['product_code']].append(data)
        
        product_codes = list(products.keys())
        random.shuffle(product_codes)
        
        # 8:2 분할
        split_idx = int(len(product_codes) * 0.8)
        train_products = product_codes[:split_idx]
        test_products = product_codes[split_idx:]
        
        print(f"전체 상품: {len(product_codes)}")
        print(f"훈련 상품: {len(train_products)}")
        print(f"테스트 상품: {len(test_products)}")
        
        train_count = 0
        test_count = 0
        
        # 훈련 데이터 복사
        for product_code in train_products:
            for data in products[product_code]:
                self.copy_single_data(data, "train")
                train_count += 1
        
        # 테스트 데이터 복사
        for product_code in test_products:
            for data in products[product_code]:
                self.copy_single_data(data, "test")
                test_count += 1
        
        print(f"✅ 복사 완료 - 훈련: {train_count}개, 테스트: {test_count}개")
        return train_count, test_count
    
    def split_and_copy_data_by_products(self, products_data):
        """상품 폴더별로 그룹화된 데이터 분할 및 복사 (상품 폴더 단위로 8:2 분할)"""
        print("📊 상품 폴더별 데이터 분할 및 복사 중...")
        
        # 상품 폴더별로 그룹화 (같은 상품의 모든 이미지가 함께 분할되도록)
        product_codes = list(products_data.keys())
        random.shuffle(product_codes)
        
        # 8:2 분할 (상품 폴더 단위)
        split_idx = int(len(product_codes) * 0.8)
        train_products = product_codes[:split_idx]
        test_products = product_codes[split_idx:]
        
        print(f"전체 상품 폴더: {len(product_codes)}개")
        print(f"훈련 상품 폴더: {len(train_products)}개")
        print(f"테스트 상품 폴더: {len(test_products)}개")
        
        train_count = 0
        test_count = 0
        
        # 훈련 데이터 복사 (상품 폴더별로 함께)
        print(f"\n📦 훈련 데이터 복사 중...")
        for product_code in train_products:
            product_items = products_data[product_code]
            print(f"  📦 {product_code}: {len(product_items)}개 이미지 (훈련)")
            
            # 같은 상품의 모든 이미지를 훈련 세트에 복사
            for data in product_items:
                self.copy_single_data(data, "train")
                train_count += 1
        
        # 테스트 데이터 복사 (상품 폴더별로 함께)
        print(f"\n📦 테스트 데이터 복사 중...")
        for product_code in test_products:
            product_items = products_data[product_code]
            print(f"  📦 {product_code}: {len(product_items)}개 이미지 (테스트)")
            
            # 같은 상품의 모든 이미지를 테스트 세트에 복사
            for data in product_items:
                self.copy_single_data(data, "test")
                test_count += 1
        
        print(f"\n✅ 복사 완료 - 훈련: {train_count}개, 테스트: {test_count}개")
        print(f"📊 상품 폴더별 분할 결과:")
        print(f"  🎯 훈련 상품 폴더: {len(train_products)}개")
        print(f"  🎯 테스트 상품 폴더: {len(test_products)}개")
        print(f"  📸 훈련 이미지: {train_count}개")
        print(f"  📸 테스트 이미지: {test_count}개")
        
        return train_count, test_count
    
    def copy_single_data(self, data, split_name):
        """단일 데이터 복사 (상품 폴더 구조 유지)"""
        image_path = data['image_path']
        yolo_bbox = data['yolo_bbox']
        product_code = data['product_code']
        
        # 파일명 생성
        filename = os.path.basename(image_path)
        base_name = os.path.splitext(filename)[0]
        
        # 상품별 폴더 생성
        product_image_dir = os.path.join(self.output_dir, split_name, "images", product_code)
        product_label_dir = os.path.join(self.output_dir, split_name, "labels", product_code)
        
        os.makedirs(product_image_dir, exist_ok=True)
        os.makedirs(product_label_dir, exist_ok=True)
        
        # 이미지 복사 (상품 폴더 안에)
        dst_image_path = os.path.join(product_image_dir, f"{base_name}.jpg")
        shutil.copy2(image_path, dst_image_path)
        
        # YOLO 라벨 파일 생성 (상품 폴더 안에)
        dst_label_path = os.path.join(product_label_dir, f"{base_name}.txt")
        with open(dst_label_path, 'w') as f:
            # 클래스 0 (물류 공간)으로 설정
            f.write(f"0 {' '.join(map(str, yolo_bbox))}\n")
    
    def create_dataset_yaml(self):
        """dataset.yaml 파일 생성"""
        yaml_content = f"""# YOLO 데이터셋 설정
path: {os.path.abspath(self.output_dir)}
train: train/images
val: test/images

# 클래스 정보
nc: 1  # 클래스 수
names: ['logistics_space']  # 클래스 이름
"""
        
        yaml_path = os.path.join(self.output_dir, "dataset.yaml")
        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)
        
        print(f"📄 dataset.yaml 생성: {yaml_path}")
    
    def process_complete_pipeline(self):
        """전체 파이프라인 실행"""
        print("🎯 통합 데이터 처리 파이프라인 시작")
        print("=" * 50)
        
        # 1단계: 유효한 데이터 수집 (상품별로 그룹화)
        valid_data, products_data = self.collect_valid_data()
        if not valid_data:
            print("❌ 유효한 데이터가 없습니다.")
            return
        
        # 2단계: 데이터셋 구조 생성
        self.create_dataset_structure()
        
        # 3단계: 데이터 분할 및 복사 (상품별로 분할)
        train_count, test_count = self.split_and_copy_data_by_products(products_data)
        
        # 4단계: dataset.yaml 생성
        self.create_dataset_yaml()
        
        # 결과 요약
        print("\n" + "=" * 50)
        print("🎉 데이터 처리 완료!")
        print(f"📁 출력 위치: {self.output_dir}")
        print(f"📊 훈련 데이터: {train_count}개")
        print(f"📊 테스트 데이터: {test_count}개")
        print(f"📊 총 데이터: {train_count + test_count}개")
        print(f"📦 총 상품 수: {len(products_data)}개")
        print("=" * 50)

def main():
    """메인 함수"""
    processor = IntegratedDataProcessor()
    processor.process_complete_pipeline()

if __name__ == "__main__":
    main()
