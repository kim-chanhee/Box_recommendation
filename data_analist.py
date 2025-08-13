import os
import json
import pandas as pd
from collections import defaultdict

def analyze_product_size_id():
    """입고물품 라벨링데이터의 물품별 size_id 분석"""
    
    # 데이터 경로 설정 (box_recommendation 폴더 기준)
    base_path = "box_recommendation/DATA/02.라벨링데이터/01_입고물품"
    
    # 실제 존재하는 모든 카테고리
    categories = [
        "01_가공식품",
        "02_신선식품",
        "03_일상용품",
        "05_의약품,의료기기", 
        "06_교육,문화용품",
        "07_디지털,가전",
        "08_가구,인테리어",
        "09_의류",
        "10_전문스포츠,레저",
        "11_패션잡화"
    ]
    
    # 결과 저장용 딕셔너리
    all_products = defaultdict(list)
    
    print("📊 물품별 size_id 분석 중...")
    print(f"📁 데이터 경로: {base_path}")
    
    # 각 카테고리별로 분석
    for category in categories:
        category_path = os.path.join(base_path, category)
        
        if not os.path.exists(category_path):
            print(f"⚠️ 카테고리 경로 없음: {category_path}")
            continue
            
        print(f"🔍 {category} 분석 중...")
        
        # 카테고리 내 상품 폴더들 (하위 카테고리 포함)
        product_count = 0
        json_count = 0
        
        # 하위 카테고리들 찾기
        subcategories = []
        for item in os.listdir(category_path):
            item_path = os.path.join(category_path, item)
            if os.path.isdir(item_path):
                subcategories.append(item)
        
        print(f"    하위 카테고리: {subcategories[:5]}...")  # 처음 5개만 출력
        
        # 각 하위 카테고리에서 상품 찾기
        for subcategory in subcategories:
            subcategory_path = os.path.join(category_path, subcategory)
            
            for product_dir in os.listdir(subcategory_path):
                product_path = os.path.join(subcategory_path, product_dir)
                
                if os.path.isdir(product_path):
                    product_count += 1
                    # JSON 파일들 찾기
                    json_files = [f for f in os.listdir(product_path) if f.endswith('.json')]
                    
                    # 디버깅: 첫 번째 상품의 파일 목록 출력
                    if product_count == 1 and category == "01_가공식품":
                        print(f"    디버깅 - {product_dir} 폴더 내용:")
                        all_files = os.listdir(product_path)
                        print(f"      전체 파일: {all_files[:5]}...")  # 처음 5개만
                        print(f"      JSON 파일: {json_files}")
                    
                    for json_file in json_files:
                        json_path = os.path.join(product_path, json_file)
                        json_count += 1
                        
                        try:
                            with open(json_path, 'r', encoding='utf-8') as f:
                                data = json.load(f)
                            
                            if "annotations" in data and len(data["annotations"]) > 0:
                                annotation = data["annotations"][0]
                                attributes = annotation.get("attributes", {})
                                
                                # size_id 추출
                                size_id = attributes.get("size_id", "N/A")
                                
                                # 실제 크기 정보도 함께 저장
                                length = attributes.get("length", 0)
                                width = attributes.get("width", 0)
                                height = attributes.get("height", 0)
                                
                                all_products['category'].append(category)
                                all_products['subcategory'].append(subcategory)
                                all_products['product_id'].append(product_dir)
                                all_products['size_id'].append(size_id)
                                all_products['length'].append(length)
                                all_products['width'].append(width)
                                all_products['height'].append(height)
                                
                        except Exception as e:
                            print(f"⚠️ 파일 읽기 오류: {json_path} - {e}")
                            continue
        
        print(f"  ✅ {category}: {product_count}개 상품, {json_count}개 JSON 파일 처리")
    
    # DataFrame 생성
    df = pd.DataFrame(all_products)
    
    if len(df) == 0:
        print("❌ 분석할 데이터가 없습니다.")
        return None
    
    # size_id 분포 분석
    print("\n🎯 size_id 분포")
    print("=" * 50)
    
    size_id_dist = df['size_id'].value_counts().sort_index()
    print("전체 size_id 분포:")
    for size_id, count in size_id_dist.items():
        print(f"  size_id {size_id}: {count}개")
    
    # 카테고리별 size_id 분포
    print(f"\n📊 카테고리별 size_id 분포")
    print("=" * 50)
    
    for category in categories:
        cat_data = df[df['category'] == category]
        if len(cat_data) > 0:
            print(f"\n{category}:")
            cat_size_dist = cat_data['size_id'].value_counts().sort_index()
            for size_id, count in cat_size_dist.items():
                print(f"  size_id {size_id}: {count}개")
    
    # 전체 통계
    print(f"\n📈 전체 통계")
    print("=" * 50)
    print(f"총 물품 수: {len(df)}개")
    print(f"고유 상품 ID 수: {df['product_id'].nunique()}개")
    print(f"고유 size_id 수: {df['size_id'].nunique()}개")
    
    # 크기 통계 (size_id별)
    print(f"\n📏 size_id별 크기 통계 (cm)")
    print("=" * 50)
    
    for size_id in sorted(df['size_id'].unique()):
        size_data = df[df['size_id'] == size_id]
        if len(size_data) > 0:
            print(f"\nsize_id {size_id}:")
            print(f"  물품 수: {len(size_data)}개")
            print(f"  평균 길이: {size_data['length'].mean():.1f}cm")
            print(f"  평균 너비: {size_data['width'].mean():.1f}cm")
            print(f"  평균 높이: {size_data['height'].mean():.1f}cm")
            print(f"  최대 치수: {size_data[['length', 'width', 'height']].max().max():.1f}cm")
    
    # 상세 정보 출력
    print(f"\n📋 상세 정보 (상위 20개)")
    print("=" * 50)
    print(df[['category', 'subcategory', 'product_id', 'size_id', 'length', 'width', 'height']].head(20).to_string(index=False))
    
    return df

# 실행
product_data = analyze_product_size_id()