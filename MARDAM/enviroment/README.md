# Môi trường DSCVRPTW với Sequential Multi-Agent MDP (sMMDP)

## Tổng quan

Đây là implementation của môi trường cho bài toán **Dynamic and Stochastic Capacitated Vehicle Routing Problem with Time Windows (DSCVRPTW)**, được thiết kế theo mô hình **Sequential Multi-Agent MDP (sMMDP)** như trong nghiên cứu **MARDAM** (Multi-Agent Reinforcement learning with Dynamic Attention Mechanisms).

## Đặc điểm của Sequential MMDP

### **Kiến trúc Sequential (Tuần tự)**

Khác với các mô hình multi-agent đồng thời, **sMMDP** hoạt động theo cách:

1. **Mỗi bước chỉ 1 xe được hành động**: Tại mỗi time step, chỉ xe **available** (sẵn sàng sớm nhất) được phép chọn hành động
2. **Thời gian tiến theo xe**: Sau khi xe available thực hiện hành động, thời gian môi trường nhảy đến thời điểm xe tiếp theo available
3. **Fully observable**: Tất cả thông tin về các xe và khách hàng đều có thể quan sát được
4. **Decentralized execution**: Mỗi xe ra quyết định độc lập dựa trên state chung

### **Lợi ích của sMMDP**

- ✅ **Giảm không gian hành động**: Thay vì phải quyết định cho tất cả xe cùng lúc, mỗi bước chỉ quyết định cho 1 xe
- ✅ **Realistic**: Phản ánh thực tế - xe quyết định khi hoàn thành công việc hiện tại
- ✅ **Tránh conflict**: Không có tình huống 2 xe cùng chọn 1 khách hàng
- ✅ **Phù hợp với Attention Mechanism**: Dễ dàng focus vào xe đang quyết định

## Đặc điểm của bài toán

### 1. **Dynamic (Động)**
- Khách hàng xuất hiện theo thời gian thực
- Không phải tất cả khách hàng đều được biết trước
- Tỷ lệ khách hàng động có thể điều chỉnh qua tham số `dynamic_ratio`

### 2. **Stochastic (Ngẫu nhiên)**
- Thời gian di chuyển có yếu tố ngẫu nhiên
- Mô phỏng điều kiện giao thông thực tế (tắc đường, thời tiết, v.v.)
- Mức độ ngẫu nhiên điều chỉnh qua tham số `stochastic_factor`

### 3. **Capacitated (Giới hạn tải trọng)**
- Mỗi xe có sức chứa tối đa
- Phải quay về depot để unload khi đầy
- Kiểm tra ràng buộc trước khi phục vụ khách hàng

### 4. **Time Windows (Khung thời gian)**
- Mỗi khách hàng có thời gian mở cửa và đóng cửa
- Xe phải đến trong khung thời gian quy định
- Vi phạm time window không được phép

## Cấu trúc Code

### File chính

```
MARDAM/
├── env.py          # Môi trường DSCVRPTW
├── test_env.py     # Test cases cho môi trường
├── example.py      # Demo sử dụng với greedy policy
└── README.md       # Tài liệu này
```

### Classes chính

#### 1. `Customer`
Đại diện cho một khách hàng với các thuộc tính:
- Vị trí (x, y)
- Nhu cầu (demand)
- Time window (open_time, close_time)
- Thời gian phục vụ (service_time)
- Thời gian xuất hiện (arrival_time) - cho khách hàng động
- Trạng thái (is_revealed, is_served)

#### 2. `Vehicle`
Đại diện cho một xe với các thuộc tính:
- Sức chứa (capacity)
- Tải hiện tại (current_load)
- Vị trí hiện tại (current_location)
- Thời gian hiện tại (current_time)
- Tuyến đường (route)
- Tổng khoảng cách (total_distance)

#### 3. `DSCVRPTWenv`
Môi trường chính với các phương thức:
- `__init__()`: Khởi tạo môi trường
- `reset()`: Reset về trạng thái ban đầu
- `step(action)`: Thực hiện một bước
- `get_state()`: Lấy trạng thái hiện tại
- `render()`: Hiển thị trạng thái
- `get_solution_summary()`: Tóm tắt giải pháp

## Cách sử dụng

### 1. Khởi tạo môi trường

```python
import pandas as pd
from env import DSCVRPTWenv

# Load dữ liệu
data = pd.read_csv('../data_dvrp/30_Customer/h30d10.csv')

# Khởi tạo môi trường
env = DSCVRPTWenv(
    data=data,
    vehicle_num=3,              # Số xe
    vehicle_capacity=100,       # Sức chứa xe
    speed=1.0,                  # Tốc độ di chuyển
    stochastic_factor=0.1,      # Hệ số ngẫu nhiên (0-1)
    dynamic_ratio=0.3           # Tỷ lệ khách hàng động (0-1)
)
```

### 2. Chạy một episode với Sequential MMDP

```python
# Reset môi trường
state = env.reset()

# Loop chính - Sequential decision making
while not env.done:
    # Lấy xe available (xe sẵn sàng sớm nhất)
    available_vehicle_id = state['available_vehicle_id']
    
    if available_vehicle_id is None:
        break
    
    # Chọn hành động CHỈ cho xe available
    # action là customer_id (int), KHÔNG phải dictionary
    action = 5  # Xe available đi đến khách hàng 5
    # hoặc action = 0 để quay về depot
    
    # Thực hiện bước
    next_state, reward, done, info = env.step(action)
    
    # Cập nhật trạng thái
    state = next_state
    
    # In thông tin
    print(f"Xe {info['vehicle_id']} phục vụ: {info['served_customers']}")
    print(f"Xe available tiếp theo: Xe {state['available_vehicle_id']}")
```

### 3. Lấy kết quả

```python
# Hiển thị trạng thái
print(env.render())

# Lấy tóm tắt giải pháp
summary = env.get_solution_summary()
print(f"Tỷ lệ phục vụ: {summary['service_rate']*100:.1f}%")
print(f"Tổng khoảng cách: {summary['total_distance']:.2f}")
print(f"Routes: {summary['routes']}")
```

## Định dạng dữ liệu

File CSV cần có các cột sau:

| Cột   | Mô tả                          | Ví dụ      |
|-------|--------------------------------|------------|
| x     | Tọa độ x                       | 33.33      |
| y     | Tọa độ y                       | 41.67      |
| demand| Nhu cầu hàng hóa               | 20         |
| open  | Thời gian mở cửa               | 0          |
| close | Thời gian đóng cửa             | 960        |
| time  | Thời gian phục vụ              | 0          |

**Lưu ý:** Dòng đầu tiên (index 0) là depot với demand=0.

## State Space (Không gian trạng thái)

State được trả về dưới dạng dictionary (theo sMMDP):

```python
{
    'customers': [
        {
            'id': int,          # ID khách hàng (>0, depot=0 không có trong list)
            'x': float,
            'y': float,
            'demand': int,
            'open_time': float,
            'close_time': float,
            'service_time': float
        },
        ...
    ],
    'vehicles': [
        {
            'id': int,
            'capacity': int,
            'current_load': int,
            'current_location': int,
            'current_time': float,
            'route': List[int]
        },
        ...
    ],
    'available_vehicle_id': int,  # CHỈ xe này được hành động (sMMDP)
    'current_time': float,
    'distance_matrix': np.ndarray,
    'num_remaining_customers': int
}
```

**Lưu ý quan trọng về sMMDP:**
- `available_vehicle_id`: Chỉ xe này được phép chọn hành động tại bước hiện tại
- Các xe khác đang "bận" (đang di chuyển hoặc phục vụ khách hàng)
- Thời gian môi trường = thời gian của xe available

## Action Space (Không gian hành động)

**Trong sMMDP, action là một số nguyên (int), KHÔNG phải dictionary:**

```python
# Action cho xe available
action = customer_id  # int

# Ví dụ:
action = 5   # Xe available phục vụ khách hàng 5
action = 0   # Xe available quay về depot
```

- `customer_id = 0`: Quay về depot
- `customer_id > 0`: Phục vụ khách hàng tương ứng

**Khác với multi-agent đồng thời:**
```python
# ❌ KHÔNG dùng (multi-agent đồng thời):
action = {0: 5, 1: 3, 2: 0}

# ✅ ĐÚNG (sMMDP):
action = 5  # Chỉ cho xe available
```

## Reward Function

Reward được tính dựa trên:

```python
reward = (số_khách_hàng_phục_vụ × 100) 
         - (tổng_khoảng_cách × 0.1) 
         - (số_hành_động_thất_bại × 10)
```

**Mục tiêu:** Tối đa hóa tổng reward

## Ràng buộc

Các hành động phải thỏa mãn:

1. ✅ **Capacity constraint**: `current_load + demand ≤ capacity`
2. ✅ **Time window constraint**: `arrival_time ≤ close_time`
3. ✅ **Revealed constraint**: Chỉ phục vụ khách hàng đã được tiết lộ
4. ✅ **Served constraint**: Không phục vụ khách hàng đã được phục vụ

## Chạy Test

```bash
cd MARDAM
python test_env.py
```

Kết quả mong đợi:
```
======================================================================
TEST 1: Khởi tạo môi trường cơ bản
✓ Test 1 thành công!

TEST 2: Thực hiện một bước đơn giản
✓ Test 2 thành công!

TEST 3: Chạy một episode đầy đủ (Greedy Policy)
✓ Test 3 thành công!

TEST 4: Kiểm tra khách hàng động
✓ Test 4 thành công!

TEST 5: Kiểm tra ràng buộc
✓ Test 5 thành công!

TẤT CẢ TEST ĐỀU THÀNH CÔNG! ✓
======================================================================
```

## Chạy Example

```bash
cd MARDAM
python example.py
```

Demo sẽ chạy một episode với greedy policy và so sánh các kịch bản khác nhau.

## Tích hợp với MARDAM

Môi trường này được thiết kế chính xác theo nghiên cứu MARDAM:

1. **Sequential Multi-Agent MDP (sMMDP)**: 
   - Mỗi bước chỉ 1 xe (xe available sớm nhất) quyết định
   - Thời gian tiến theo xe, không phải clock time
   - Fully observable cho tất cả agents

2. **Attention Mechanisms**: 
   - State representation tách biệt customers và vehicles
   - Dễ dàng áp dụng attention cho xe available
   - Focus vào thông tin liên quan

3. **Dynamic adaptation**: 
   - Hỗ trợ khách hàng động xuất hiện theo thời gian
   - Reveal customers khi current_time đạt arrival_time

4. **Stochastic robustness**: 
   - Thời gian di chuyển ngẫu nhiên
   - Test khả năng robust của policy

5. **Centralized Training Decentralized Execution (CTDE)**:
   - Training: Có thể access toàn bộ state
   - Execution: Mỗi xe quyết định độc lập khi available

## Tham số quan trọng

| Tham số           | Mô tả                                    | Giá trị mặc định | Khuyến nghị      |
|-------------------|------------------------------------------|------------------|------------------|
| vehicle_num       | Số lượng xe                              | -                | 2-5              |
| vehicle_capacity  | Sức chứa xe                              | 100              | 80-150           |
| speed             | Tốc độ di chuyển                         | 1.0              | 0.5-2.0          |
| stochastic_factor | Hệ số biến động thời gian (0=tĩnh)      | 0.1              | 0.0-0.3          |
| dynamic_ratio     | Tỷ lệ khách hàng động (0=tất cả static) | 0.5              | 0.0-0.7          |

## Kịch bản thử nghiệm

### Kịch bản 1: Static CVRPTW
```python
env = DSCVRPTWenv(data, vehicle_num=3, 
                  stochastic_factor=0.0, dynamic_ratio=0.0)
```

### Kịch bản 2: Dynamic CVRPTW
```python
env = DSCVRPTWenv(data, vehicle_num=3, 
                  stochastic_factor=0.0, dynamic_ratio=0.5)
```

### Kịch bản 3: Stochastic CVRPTW
```python
env = DSCVRPTWenv(data, vehicle_num=3, 
                  stochastic_factor=0.2, dynamic_ratio=0.0)
```

### Kịch bản 4: DS-CVRPTW (Full)
```python
env = DSCVRPTWenv(data, vehicle_num=3, 
                  stochastic_factor=0.15, dynamic_ratio=0.4)
```

## Datasets

Môi trường hỗ trợ các dataset trong thư mục `data_dvrp/`:

- `30_Customer/`: 30 khách hàng (h30d10, h30d15, h30d20)
- `50_Customer/`: 50 khách hàng (h50d10, h50d20, h50d30)
- `80_Customer/`: 80 khách hàng (h80d20, h80d40, h80d60)
- `100_Customer/`: 100 khách hàng (h100d20, h100d40, h100d60, h100d80)

## Performance Metrics

Các metrics quan trọng:

1. **Service Rate**: Tỷ lệ khách hàng được phục vụ
2. **Total Distance**: Tổng khoảng cách di chuyển
3. **Total Reward**: Tổng reward tích lũy
4. **Vehicles Used**: Số xe thực sự sử dụng
5. **Completion Time**: Thời gian hoàn thành

## Tài liệu tham khảo

- **Luận án gốc**: Guillaume Bono, "Deep multi-agent reinforcement learning for dynamic and stochastic vehicle routing problems", Université de Lyon, 2020
- **Link**: https://theses.hal.science/tel-03098433/

## Tác giả & License

Implementation cho mục đích nghiên cứu và học tập.

---

**Lưu ý:** Đây là implementation đơn giản hóa để demo. Để training MARDAM đầy đủ cần thêm:
- Neural network architecture (Attention mechanisms)
- Actor-Critic training loop
- Experience replay buffer
- Centralized Training Decentralized Execution (CTDE)
