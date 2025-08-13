#!/usr/bin/env python3
"""
스마트 박스 추천 시스템 - 수정 버전
bbox 수치 + 실제 물체 길이 데이터 학습 → 이미지로 박스 추천
"""
import os
import json
import sys

def check_dependencies():
    """필요한 라이브러리 확인"""
    required_packages = ['numpy', 'sklearn', 'ultralytics']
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
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, r2_score
    from ultralytics import YOLO
    import pickle
except ImportError as e:
    print(f"❌ 라이브러리 import 오류: {e}")
    print("필요한 라이브러리를 설치해주세요.")
    sys.exit(1)

class SmartBoxRecommendation:
    def __init__(self):
        """스마트 박스 추천 시스템 초기화"""
        # YOLO 모델 경로 설정 (model_training 폴더에서 찾기)
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "model_training", "yolov8n.pt")
        
        if os.path.exists(model_path):
            self.yolo_model = YOLO(model_path)
        else:
            print(f"⚠️ YOLO 모델 파일을 찾을 수 없습니다: {model_path}")
            self.yolo_model = None
        
        self.size_models = None
        
        # 표준 박스 크기 정의 (6개 카테고리)
        self.standard_boxes = {
            "size_1": {"name": "극소형 박스", "max_size": 25, "max_weight": 3.0},
            "size_2": {"name": "소형 박스", "max_size": 35, "max_weight": 8.0},
            "size_3": {"name": "중형 박스", "max_size": 50, "max_weight": 15.0},
            "size_4": {"name": "대형 박스", "max_size": 55, "max_weight": 25.0},
            "size_5": {"name": "특대형 박스", "max_size": 60, "max_weight": 35.0},
            "size_6": {"name": "초대형 박스", "max_size": 80, "max_weight": 20.0}
        }
    
    def load_training_data(self, json_data_path):
        """JSON 파일에서 bbox와 실제 크기 데이터 로드 (하위 카테고리 포함)"""
        print("📊 학습 데이터 로드 중...")
        training_data = []
        
        if not os.path.exists(json_data_path):
            print(f"❌ 데이터 경로를 찾을 수 없습니다: {json_data_path}")
            return training_data
        
        # 하위 카테고리까지 포함하여 데이터 로드
        for category_dir in os.listdir(json_data_path):
            category_path = os.path.join(json_data_path, category_dir)
            if os.path.isdir(category_path):
                # 하위 카테고리들 찾기
                for subcategory_dir in os.listdir(category_path):
                    subcategory_path = os.path.join(category_path, subcategory_dir)
                    if os.path.isdir(subcategory_path):
                        for product_dir in os.listdir(subcategory_path):
                            product_path = os.path.join(subcategory_path, product_dir)
                            if os.path.isdir(product_path):
                                json_files = [f for f in os.listdir(product_path) if f.endswith('.json')]
                                if json_files:
                                    json_path = os.path.join(product_path, json_files[0])
                                    try:
                                        with open(json_path, 'r', encoding='utf-8') as f:
                                            data = json.load(f)
                                        
                                        if "annotations" in data and len(data["annotations"]) > 0:
                                            annotation = data["annotations"][0]
                                            bbox = annotation.get("bbox", [])
                                            attributes = annotation.get("attributes", {})
                                            
                                            real_length = attributes.get("length", 0)
                                            real_width = attributes.get("width", 0)
                                            real_height = attributes.get("height", 0)
                                            
                                            if len(bbox) >= 4 and real_length > 0 and real_width > 0:
                                                training_data.append({
                                                    "bbox_width": bbox[2] if len(bbox) > 2 else 0,
                                                    "bbox_height": bbox[3] if len(bbox) > 3 else 0,
                                                    "bbox_area": (bbox[2] if len(bbox) > 2 else 0) * (bbox[3] if len(bbox) > 3 else 0),
                                                    "bbox_ratio": (bbox[2] if len(bbox) > 2 else 0) / (bbox[3] if len(bbox) > 3 else 1),
                                                    "real_length": real_length,
                                                    "real_width": real_width,
                                                    "real_height": real_height,
                                                    "fragile": attributes.get("fragile", False),
                                                    "irregular": attributes.get("irregular", False)
                                                })
                                    except Exception as e:
                                        print(f"⚠️ 파일 읽기 오류: {json_path} - {e}")
                                        continue
        
        print(f"✅ 총 {len(training_data)}개 학습 데이터 수집 완료")
        return training_data
    
    def train_size_estimation_models(self, training_data):
        """bbox → 실제 크기 추정 모델 학습"""
        print("🤖 크기 추정 모델 학습 중...")
        
        # 특성 준비
        features = []
        targets = {"length": [], "width": [], "height": []}
        
        for item in training_data:
            feature = [
                item["bbox_width"], item["bbox_height"], item["bbox_area"],
                item["bbox_ratio"], 1 if item["fragile"] else 0, 1 if item["irregular"] else 0
            ]
            features.append(feature)
            targets["length"].append(item["real_length"])
            targets["width"].append(item["real_width"])
            targets["height"].append(item["real_height"])
        
        features = np.array(features)
        self.size_models = {}
        
        # 각 차원별로 모델 학습
        for dimension in ["length", "width", "height"]:
            X_train, X_test, y_train, y_test = train_test_split(
                features, targets[dimension], test_size=0.2, random_state=42
            )
            
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            print(f"  📏 {dimension} 모델: MAE {mae:.2f}cm, R² {r2:.3f}")
            self.size_models[dimension] = model
        
        # 모델 저장
        with open("size_estimation_models.pkl", 'wb') as f:
            pickle.dump(self.size_models, f)
        print("💾 모델 저장 완료")
        
        return self.size_models
    
    def load_models(self):
        """학습된 모델 로드"""
        if os.path.exists("size_estimation_models.pkl"):
            with open("size_estimation_models.pkl", 'rb') as f:
                self.size_models = pickle.load(f)
            return True
        return False
    
    def estimate_real_size(self, bbox_width, bbox_height, fragile=False, irregular=False):
        """bbox로부터 실제 크기 추정"""
        if self.size_models is None:
            return None
        
        bbox_area = bbox_width * bbox_height
        features = np.array([[
            bbox_width, bbox_height, bbox_area,
            bbox_width / bbox_height if bbox_height > 0 else 1,
            1 if fragile else 0, 1 if irregular else 0
        ]])
        
        estimated_size = {}
        for dimension, model in self.size_models.items():
            if model is not None:
                estimated_size[dimension] = max(0, model.predict(features)[0])
        
        return estimated_size
    
    def detect_and_estimate(self, image_folder):
        """이미지 폴더에서 객체 탐지 및 크기 추정"""
        print(f"🔍 이미지 분석: {image_folder}")
        
        results = []
        image_files = [f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        for image_file in image_files:
            image_path = os.path.join(image_folder, image_file)
            
            # YOLO 예측
            yolo_results = self.yolo_model.predict(image_path, conf=0.1, save=False)
            
            if yolo_results[0].boxes is not None and len(yolo_results[0].boxes) > 0:
                # YOLO 탐지 결과 사용
                box = yolo_results[0].boxes[0]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                width, height = x2 - x1, y2 - y1
                confidence = box.conf.item()
            else:
                # 이미지 전체를 객체로 간주
                from PIL import Image
                try:
                    img = Image.open(image_path)
                    width, height = img.size
                    confidence = 0.5
                except:
                    continue
            
            # 크기 추정
            estimated_size = self.estimate_real_size(width, height)
            if estimated_size:
                results.append({
                    "image": image_file,
                    "width": width, "height": height,
                    "estimated_size": estimated_size,
                    "confidence": confidence
                })
        
        return results
    
    def recommend_box_size(self, estimated_size):
        """추정된 크기로 박스 추천"""
        if not estimated_size:
            return None
        
        max_dimension = max(estimated_size.get("length", 0), 
                          estimated_size.get("width", 0), 
                          estimated_size.get("height", 0))
        
        # 박스 크기 결정 (6개 카테고리)
        if max_dimension <= 25:
            recommended = "size_1"
        elif max_dimension <= 35:
            recommended = "size_2"
        elif max_dimension <= 50:
            recommended = "size_3"
        elif max_dimension <= 55:
            recommended = "size_4"
        elif max_dimension <= 60:
            recommended = "size_5"
        else:
            recommended = "size_6"
        
        box_info = self.standard_boxes[recommended]
        
        # 신뢰도 계산
        length_fit = min(estimated_size.get("length", 0) / box_info["max_size"], 1.0)
        width_fit = min(estimated_size.get("width", 0) / box_info["max_size"], 1.0)
        height_fit = min(estimated_size.get("height", 0) / box_info["max_size"], 1.0)
        confidence = (length_fit + width_fit + height_fit) / 3
        
        return {
            "recommended_size": recommended,
            "box_info": box_info,
            "confidence": min(confidence, 1.0)
        }
    
    def analyze_product(self, product_folder):
        """한 상품의 여러 이미지를 종합 분석하여 박스 추천"""
        print("🎯 상품별 통합 박스 추천")
        print("=" * 40)
        
        # 모델 로드
        if not self.load_models():
            print("❌ 학습된 모델을 찾을 수 없습니다.")
            return
        
        # 이미지 분석
        results = self.detect_and_estimate(product_folder)
        
        if not results:
            print("❌ 분석할 이미지가 없습니다.")
            return
        
        print(f"📦 분석된 이미지: {len(results)}개")
        
        # 통합 분석
        all_lengths, all_widths, all_heights, all_confidences = [], [], [], []
        
        for result in results:
            size = result["estimated_size"]
            confidence = result["confidence"]
            
            all_lengths.append(size["length"])
            all_widths.append(size["width"])
            all_heights.append(size["height"])
            all_confidences.append(confidence)
        
        # 가중 평균으로 통합 크기 계산
        weights = np.array(all_confidences) / np.sum(all_confidences)
        integrated_size = {
            "length": np.average(all_lengths, weights=weights),
            "width": np.average(all_widths, weights=weights),
            "height": np.average(all_heights, weights=weights)
        }
        
        # 최종 박스 추천
        final_recommendation = self.recommend_box_size(integrated_size)
        
        # 결과 출력
        print(f"\n📏 통합 추정 크기: {integrated_size['length']:.1f}×{integrated_size['width']:.1f}×{integrated_size['height']:.1f}cm")
        print(f"🎯 최종 추천: {final_recommendation['box_info']['name']}")
        print(f"📈 신뢰도: {final_recommendation['confidence']:.2f}")
        
        # 개별 결과 요약
        box_counts = {}
        for result in results:
            recommendation = self.recommend_box_size(result["estimated_size"])
            size = recommendation["recommended_size"]
            box_counts[size] = box_counts.get(size, 0) + 1
        
        print(f"\n📊 개별 추천 분포:")
        for size, count in box_counts.items():
            percentage = (count / len(results)) * 100
            print(f"  {self.standard_boxes[size]['name']}: {count}개 ({percentage:.1f}%)")
        
        # 결과 저장
        output = {
            "product_folder": product_folder,
            "total_images": len(results),
            "integrated_size": integrated_size,
            "final_recommendation": final_recommendation,
            "individual_distribution": box_counts
        }
        
        with open("smart_box_recommendations.json", 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        
        print(f"\n📁 결과 저장: smart_box_recommendations.json")
        print("✅ 분석 완료!")

def main():
    """메인 함수"""
    print("🎯 스마트 박스 추천 시스템")
    print("=" * 50)
    
    # 0. 의존성 확인
    if not check_dependencies():
        return
    
    system = SmartBoxRecommendation()
    
    print("1. 모델 학습")
    print("2. 상품 분석")
    
    choice = input("선택하세요 (1 또는 2): ").strip()
    
    if choice == "1":
        # 모델 학습 (하위 카테고리 포함)
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        json_data_path = os.path.join(base_dir, "DATA/02.라벨링데이터/01_입고물품")
        
        print(f"📁 데이터 경로: {json_data_path}")
        print("🔄 하위 카테고리를 포함한 전체 데이터 학습 중...")
        
        training_data = system.load_training_data(json_data_path)
        
        if len(training_data) >= 10:
            system.train_size_estimation_models(training_data)
            print("🎉 모델 학습이 완료되었습니다!")
            print(f"📊 총 {len(training_data)}개 데이터로 학습 완료")
        else:
            print(f"❌ 학습 데이터가 부족합니다: {len(training_data)}개 (최소 10개 필요)")
    
    elif choice == "2":
        # 상품 분석 (이미지 기반)
        product_folder = input("상품 이미지 폴더 경로를 입력하세요: ").strip()
        if os.path.exists(product_folder):
            system.analyze_product(product_folder)
        else:
            print("❌ 폴더를 찾을 수 없습니다.")
    
    else:
        print("❌ 잘못된 선택입니다.")

if __name__ == "__main__":
    main() 
