"""
Demo chi tiết về cách Sequential Multi-Agent MDP (sMMDP) hoạt động
So sánh với multi-agent đồng thời
"""

import pandas as pd
import numpy as np
from env import DSCVRPTWenv


def demo_sequential_mmdp():
    """Demo chi tiết Sequential MMDP"""
    
    print("\n" + "="*80)
    print("DEMO: SEQUENTIAL MULTI-AGENT MDP (sMMDP)")
    print("="*80 + "\n")
    
    # Load dữ liệu nhỏ
    data = pd.read_csv('../data_dvrp/30_Customer/h30d10.csv')
    
    # Khởi tạo môi trường với 2 xe
    env = DSCVRPTWenv(
        data=data,
        vehicle_num=2,
        vehicle_capacity=100,
        speed=1.0,
        stochastic_factor=0.0,  # Tắt random để dễ theo dõi
        dynamic_ratio=0.0        # Tất cả khách hàng có sẵn
    )
    
    state = env.reset()
    
    print("Trạng thái ban đầu:")
    print(f"  - Tổng khách hàng: {len(state['customers'])}")
    print(f"  - Số xe: {len(state['vehicles'])}")
    print(f"  - Thời gian môi trường: {state['current_time']:.2f}")
    print()
    
    print("Thông tin các xe:")
    for v in state['vehicles']:
        status = " [AVAILABLE]" if v['id'] == state['available_vehicle_id'] else ""
        print(f"  Xe {v['id']}{status}: vị trí={v['current_location']}, "
              f"thời gian={v['current_time']:.2f}, tải={v['current_load']}/{v['capacity']}")
    print()
    
    # Chạy 10 bước đầu tiên và theo dõi chi tiết
    print("="*80)
    print("CHI TIẾT 10 BƯỚC ĐẦU TIÊN")
    print("="*80 + "\n")
    
    for step in range(1, 11):
        # Lấy xe available
        available_id = state['available_vehicle_id']
        
        if available_id is None:
            print("❌ Không còn xe available!")
            break
        
        # Lấy thông tin xe available
        vehicle_info = [v for v in state['vehicles'] if v['id'] == available_id][0]
        
        print(f"📍 BƯỚC {step}:")
        print(f"  Thời gian môi trường: {state['current_time']:.2f}")
        print(f"  Xe available: Xe {available_id} (vị trí={vehicle_info['current_location']}, "
              f"tải={vehicle_info['current_load']}/{vehicle_info['capacity']})")
        
        # Chọn khách hàng gần nhất (greedy)
        current_loc = vehicle_info['current_location']
        min_distance = float('inf')
        best_customer = None
        
        for customer in state['customers']:
            cid = customer['id']
            if cid == 0:  # Bỏ qua depot
                continue
            distance = env.distance_matrix[current_loc][cid]
            if distance < min_distance:
                min_distance = distance
                best_customer = cid
    
        
        if best_customer is None:
            action = 0  # Quay về depot
            print(f"  ➡️  Hành động: Xe {available_id} quay về DEPOT")
        else:
            action = best_customer
            print(f"  ➡️  Hành động: Xe {available_id} -> Khách hàng {action} (khoảng cách: {min_distance:.2f})")
        
        # Thực hiện action
        next_state, reward, done, info = env.step(action)
        
        if info['served_customers']:
            print(f"  ✅ Phục vụ thành công: {info['served_customers']}")
        if info['failed_actions']:
            print(f"  ❌ Thất bại: {info['failed_actions'][0]['reason']}")
        
        print(f"  💰 Reward: {reward:.2f}")
        
        # Hiển thị trạng thái các xe sau khi thực hiện
        print(f"  Trạng thái các xe:")
        for v in next_state['vehicles']:
            status = " [NEXT AVAILABLE]" if v['id'] == next_state['available_vehicle_id'] else ""
            print(f"    Xe {v['id']}{status}: vị trí={v['current_location']}, "
                  f"thời gian={v['current_time']:.2f}, tải={v['current_load']}/{v['capacity']}")
        
        print()
        
        state = next_state
        
        if done:
            print("🏁 Episode kết thúc!")
            break
    
    print("\n" + "="*80)
    print("GIẢI THÍCH SEQUENTIAL MMDP")
    print("="*80)
    print("""
1. MỖI BƯỚC CHỈ 1 XE QUYẾT ĐỊNH:
   - Tại mỗi time step, chỉ xe "available" (sẵn sàng sớm nhất) được hành động
   - Các xe khác đang bận (di chuyển hoặc phục vụ)

2. THỜI GIAN TIẾN THEO XE:
   - Sau khi xe available thực hiện action và hoàn thành
   - Thời gian môi trường nhảy đến thời điểm xe tiếp theo available
   - KHÔNG phải clock time đều đặn!

3. XE AVAILABLE = XE CÓ current_time NHỎ NHẤT:
   - Xe 0: time=10, Xe 1: time=5  => Xe 1 available
   - Sau khi Xe 1 phục vụ => time=15 => Xe 0 available tiếp
   - Cứ như vậy, xen kẽ giữa các xe

4. LỢI ÍCH:
   - Giảm không gian action (chỉ 1 xe thay vì tất cả)
   - Tránh conflict (2 xe chọn cùng khách hàng)
   - Phù hợp với thực tế (xe quyết định khi rảnh)
   - Dễ áp dụng Attention Mechanism
    """)


def compare_sequential_vs_simultaneous():
    """So sánh Sequential vs Simultaneous decision making"""
    
    print("\n" + "="*80)
    print("SO SÁNH: SEQUENTIAL vs SIMULTANEOUS")
    print("="*80 + "\n")
    
    print("┌─────────────────────────┬───────────────────────────┬──────────────────────────┐")
    print("│ Đặc điểm                │ Sequential (sMMDP)        │ Simultaneous             │")
    print("├─────────────────────────┼───────────────────────────┼──────────────────────────┤")
    print("│ Số agent quyết định/step│ 1 (xe available)          │ Tất cả cùng lúc          │")
    print("│ Action space            │ int (customer_id)         │ Dict {v_id: c_id}        │")
    print("│ Thời gian tiến          │ Nhảy theo xe              │ Clock time đều           │")
    print("│ Coordination            │ Tự nhiên (tuần tự)        │ Cần cơ chế phối hợp      │")
    print("│ Conflict                │ Không có                  │ Có thể xảy ra            │")
    print("│ Complexity              │ Thấp hơn                  │ Cao hơn                  │")
    print("│ Realistic               │ Cao                       │ Trung bình               │")
    print("└─────────────────────────┴───────────────────────────┴──────────────────────────┘")
    
    print("\nVÍ DỤ:")
    print("\n1️⃣  SEQUENTIAL (sMMDP):")
    print("    Step 1: Xe 0 (t=0) available → chọn khách hàng 5 → t=10")
    print("    Step 2: Xe 1 (t=0) available → chọn khách hàng 3 → t=8")
    print("    Step 3: Xe 1 (t=8) available → chọn khách hàng 7 → t=15")
    print("    Step 4: Xe 0 (t=10) available → chọn khách hàng 2 → t=18")
    print("    ...")
    
    print("\n2️⃣  SIMULTANEOUS:")
    print("    Step 1 (t=0): {Xe 0 → 5, Xe 1 → 3} (cả 2 cùng quyết định)")
    print("    Step 2 (t=1): {Xe 0 → 2, Xe 1 → 7}")
    print("    Step 3 (t=2): {Xe 0 → wait, Xe 1 → 4}")
    print("    ...")
    
    print("\n💡 KẾT LUẬN:")
    print("    - sMMDP phù hợp hơn với VRP (decision khi xe rảnh)")
    print("    - sMMDP dễ training hơn (action space nhỏ hơn)")
    print("    - sMMDP là lựa chọn của MARDAM!")


def visualize_time_progression():
    """Minh họa cách thời gian tiến triển trong sMMDP"""
    
    print("\n" + "="*80)
    print("MINH HỌA: THỜI GIAN TIẾN TRIỂN TRONG sMMDP")
    print("="*80 + "\n")
    
    print("Ví dụ với 3 xe:\n")
    
    timeline = [
        (0, "Xe 0", "available", "→ Khách 5"),
        (0, "Xe 1", "available", ""),
        (0, "Xe 2", "available", ""),
        (15, "Xe 0", "busy", "đang phục vụ KH 5"),
        (0, "Xe 1", "AVAILABLE", "→ Khách 3"),
        (0, "Xe 2", "wait", ""),
        (15, "Xe 0", "busy", "đang phục vụ KH 5"),
        (12, "Xe 1", "busy", "đang phục vụ KH 3"),
        (0, "Xe 2", "AVAILABLE", "→ Khách 7"),
        (15, "Xe 0", "busy", "hoàn thành, t=15"),
        (12, "Xe 1", "AVAILABLE", "→ Khách 9"),
        (18, "Xe 2", "busy", "đang phục vụ KH 7"),
    ]
    
    print("Time  │ Xe 0          │ Xe 1          │ Xe 2          │ Available │ Action")
    print("──────┼───────────────┼───────────────┼───────────────┼───────────┼─────────────")
    
    steps = [
        (0, "depot (t=0)", "depot (t=0)", "depot (t=0)", "Xe 0", "Xe 0 → KH 5"),
        (0, "→ KH 5", "depot (t=0)", "depot (t=0)", "Xe 1", "Xe 1 → KH 3"),
        (0, "→ KH 5", "→ KH 3", "depot (t=0)", "Xe 2", "Xe 2 → KH 7"),
        (12, "→ KH 5", "KH 3 (t=12)", "→ KH 7", "Xe 1", "Xe 1 → KH 9"),
        (15, "depot (t=15)", "→ KH 9", "→ KH 7", "Xe 0", "Xe 0 → KH 2"),
    ]
    
    for t, xe0, xe1, xe2, avail, action in steps:
        print(f"  {t:2d}  │ {xe0:13s} │ {xe1:13s} │ {xe2:13s} │ {avail:9s} │ {action}")
    
    print("\n📌 CHÚ Ý:")
    print("   - Mỗi hàng = 1 decision step (KHÔNG phải 1 giây!)")
    print("   - Thời gian nhảy đến xe available tiếp theo")
    print("   - Xe available = xe có current_time nhỏ nhất")
    print("   - Các xe khác đang 'bận' trong lúc đó")


if __name__ == "__main__":
    np.random.seed(42)
    
    # Demo Sequential MMDP
    demo_sequential_mmdp()
    
    # So sánh
    compare_sequential_vs_simultaneous()
    
    # Visualize thời gian
    visualize_time_progression()
    
    print("\n" + "="*80)
    print("🎓 HỌC TỪ MARDAM")
    print("="*80)
    print("""
Sequential Multi-Agent MDP (sMMDP) là một đóng góp quan trọng của MARDAM:

1. Mô hình hóa CHÍNH XÁC bản chất của VRP:
   - Xe quyết định khi hoàn thành công việc (available)
   - Không phải clock time đều đặn

2. Giảm complexity:
   - Action space: O(n) thay vì O(n^m) với m xe
   - Dễ training hơn nhiều

3. Fully observable nhưng decentralized:
   - Training: access toàn bộ state (CTDE)
   - Execution: mỗi xe quyết định độc lập

4. Phù hợp với Attention Mechanism:
   - Focus vào xe available
   - Attention trên khách hàng
   - Attention trên các xe khác (coordination)

5. Khả năng generalization:
   - Policy học được có thể áp dụng cho số xe khác nhau
   - Không phụ thuộc vào thứ tự cụ thể của xe
    """)
    
    print("\n✅ Đọc thêm: https://theses.hal.science/tel-03098433/")
