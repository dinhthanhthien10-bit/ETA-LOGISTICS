import requests
import json


URL = "http://127.0.0.1:5000/predict"


test_cases = [
    {
        "name": "Mẫu 1 - Đơn bình thường",
        "data": {
            "market_id": "1.0",
            "order_protocol": "1.0",
            "store_primary_category": "american",
            "store_id": "123",
            "total_items": 3,
            "subtotal": 2500,
            "num_distinct_items": 2,
            "min_item_price": 500,
            "max_item_price": 1500,
            "total_onshift_partners": 40,
            "total_busy_partners": 20,
            "total_outstanding_orders": 30,
            "estimated_order_place_duration": 251,
            "estimated_store_to_consumer_driving_duration": 350,
            "created_at": "2015-02-14T14:30"
        }
    },
    {
        "name": "Mẫu 2 - Tải cao, nhiều đơn tồn",
        "data": {
            "market_id": "1.0",
            "order_protocol": "1.0",
            "store_primary_category": "american",
            "store_id": "123",
            "total_items": 8,
            "subtotal": 9000,
            "num_distinct_items": 6,
            "min_item_price": 500,
            "max_item_price": 2500,
            "total_onshift_partners": 10,
            "total_busy_partners": 10,
            "total_outstanding_orders": 100,
            "estimated_order_place_duration": 446,
            "estimated_store_to_consumer_driving_duration": 750,
            "created_at": "2015-02-14T18:30"
        }
    },
    {
        "name": "Mẫu 3 - Đơn nhỏ, tài xế rảnh",
        "data": {
            "market_id": "1.0",
            "order_protocol": "1.0",
            "store_primary_category": "american",
            "store_id": "123",
            "total_items": 1,
            "subtotal": 1000,
            "num_distinct_items": 1,
            "min_item_price": 500,
            "max_item_price": 1000,
            "total_onshift_partners": 60,
            "total_busy_partners": 10,
            "total_outstanding_orders": 5,
            "estimated_order_place_duration": 251,
            "estimated_store_to_consumer_driving_duration": 300,
            "created_at": "2015-02-14T10:30"
        }
    }
]


def main():
    print("Bắt đầu test API dự đoán ETA...\n")

    for case in test_cases:
        print("=" * 50)
        print(case["name"])

        try:
            response = requests.post(URL, json=case["data"], timeout=10)

            print("Status code:", response.status_code)

            result = response.json()
            print(json.dumps(result, indent=4, ensure_ascii=False))

        except Exception as e:
            print("Lỗi khi gọi API:", e)

    print("\nTest hoàn tất.")


if __name__ == "__main__":
    main()