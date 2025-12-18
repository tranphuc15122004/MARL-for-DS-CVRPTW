"""
Example sử dụng môi trường DSCVRPTW với một chiến lược đơn giản
"""

import pandas as pd
import numpy as np
from env import DSCVRPTWenv


def simple_greedy_policy(env, state):
    """
    Chiến lược greedy đơn giản cho Sequential MMDP
    Chỉ xe available được chọn hành động
    Xe chọn khách hàng gần nhất có thể phục vụ
    
    Returns:
        action: customer_id - hành động của xe available
    """
    # Lấy xe available từ state
    available_vehicle_id = state.get('available_vehicle_id')
    
    if available_vehicle_id is None:
        return None
    
    # Tìm thông tin xe available
    vehicle_info = None
    for v in state['vehicles']:
        if v['id'] == available_vehicle_id:
            vehicle_info = v
            break
    
    if vehicle_info is None:
        return None
    
    current_loc = vehicle_info['current_location']
    current_load = vehicle_info['current_load']
    current_time = vehicle_info['current_time']
    capacity = vehicle_info['capacity']
    
    # Nếu xe đã tải quá 80% capacity, quay về depot
    if current_load > capacity * 0.8 and current_loc != 0:
        return 0
    
    # Tìm khách hàng gần nhất khả thi
    min_distance = float('inf')
    best_customer = None
    
    for customer_info in state['customers']:
        customer_id = customer_info['id']
        
        # Bỏ qua depot
        if customer_id == 0:
            continue
        
        demand = customer_info['demand']
        
        # Kiểm tra ràng buộc sức chứa
        if current_load + demand > capacity:
            continue
        
        # Tính khoảng cách
        distance = env.distance_matrix[current_loc][customer_id]
        
        # Kiểm tra time window (đơn giản hóa)
        travel_time = distance / env.speed
        arrival_time = current_time + travel_time
        
        if arrival_time > customer_info['close_time']:
            continue
        
        if distance < min_distance:
            min_distance = distance
            best_customer = customer_id
    
    if best_customer is not None:
        return best_customer
    elif current_loc != 0:
        # Không tìm thấy khách hàng khả thi, quay về depot
        return 0
    else:
        # Đang ở depot và không có khách hàng khả thi
        return 0


def run_episode(data_path, vehicle_num=3, max_steps=200, verbose=True):
    """Run a full episode"""
    
    # Load data
    data = pd.read_csv(data_path)
    if verbose:
        print(f"Loaded {len(data)} points from {data_path}")
    
    # Initialize environment
    env = DSCVRPTWenv(
        data=data,
        vehicle_num=vehicle_num,
        vehicle_capacity=100,
        speed=1.0,
        stochastic_factor=0.05,  # 5% travel time variance
        dynamic_ratio=0.3  # 30% dynamic customers
    )
    
    # Reset environment
    state = env.reset()
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"START EPISODE (Sequential MMDP)")
        print(f"{'='*70}")
        print(f"Number of vehicles: {vehicle_num}")
        print(f"Number of customers: {env.num_customers - 1}")
        print(f"Initially revealed customers: {len(state['customers'])}")
        print(f"Max time: {env.max_time:.2f}")
        print(f"First available vehicle: Vehicle {state['available_vehicle_id']}")
    
    step_count = 0
    total_served = 0
    
    # Run episode
    while not env.done and step_count < max_steps:
        step_count += 1
        
        # Select action by policy (only for available vehicle)
        action = simple_greedy_policy(env, state)
        
        if action is None:
            # No feasible action
            if verbose:
                print(f"\n\u26a0 Step {step_count}: No feasible action")
            break
        
        # Execute action
        next_state, reward, done, info = env.step(action)
        
        # Update statistics
        if info['served_customers']:
            total_served += len(info['served_customers'])
            if verbose and step_count % 10 == 0:
                print(f"\nStep {step_count}:")
                print(f"  Vehicle {info['vehicle_id']} served customers {info['served_customers']}")
                print(f"  Total customers served: {total_served}/{env.num_customers-1}")
                print(f"  Step reward: {reward:.2f}")
                print(f"  Total reward: {env.total_reward:.2f}")
                if next_state['available_vehicle_id'] is not None:
                    print(f"  Next available vehicle: Vehicle {next_state['available_vehicle_id']}")
        
        state = next_state
    
    # End episode
    if verbose:
        print(env.render())
    
    # Results summary
    summary = env.get_solution_summary()
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"EPISODE RESULTS")
        print(f"{'='*70}")
        print(f"Total steps: {step_count}")
        print(f"Total distance: {summary['total_distance']:.2f}")
        print(f"Customers served: {summary['served_customers']}/{summary['total_customers']}")
        print(f"Service rate: {summary['service_rate']*100:.1f}%")
        print(f"Total reward: {summary['total_reward']:.2f}")
        print(f"Vehicles used: {summary['num_vehicles_used']}")
        
        print(f"\n{'='*70}")
        print(f"ROUTES")
        print(f"{'='*70}")
        for vehicle_id, route in summary['routes'].items():
            distance = env.vehicles[vehicle_id].total_distance
            print(f"Vehicle {vehicle_id}: {' -> '.join(map(str, route))}")
            print(f"  Distance: {distance:.2f}")
    
    return env, summary


def compare_scenarios():
    """Compare different scenarios"""
    
    print(f"\n{'='*70}")
    print(f"SCENARIO COMPARISON")
    print(f"{'='*70}\n")
    
    data_path = '../data_dvrp/30_Customer/h30d10.csv'
    results = []
    
    # Scenario 1: Static (no dynamic customers)
    print("Scenario 1: Static environment")
    print("-" * 70)
    data = pd.read_csv(data_path)
    env1 = DSCVRPTWenv(
        data=data, vehicle_num=3, vehicle_capacity=100,
        speed=1.0, stochastic_factor=0.0, dynamic_ratio=0.0
    )
    state = env1.reset()
    for _ in range(100):
        if env1.done:
            break
        action = simple_greedy_policy(env1, state)
        if action is None:
            break
        state, _, _, _ = env1.step(action)
    
    summary1 = env1.get_solution_summary()
    print(f"Result: {summary1['served_customers']}/{summary1['total_customers']} customers, "
          f"Distance: {summary1['total_distance']:.2f}\n")
    results.append(('Static', summary1))
    
    # Scenario 2: Dynamic (with dynamic customers)
    print("Scenario 2: Dynamic environment")
    print("-" * 70)
    env2 = DSCVRPTWenv(
        data=data, vehicle_num=3, vehicle_capacity=100,
        speed=1.0, stochastic_factor=0.0, dynamic_ratio=0.5
    )
    state = env2.reset()
    for _ in range(100):
        if env2.done:
            break
        action = simple_greedy_policy(env2, state)
        if action is None:
            break
        state, _, _, _ = env2.step(action)
    
    summary2 = env2.get_solution_summary()
    print(f"Result: {summary2['served_customers']}/{summary2['total_customers']} customers, "
          f"Distance: {summary2['total_distance']:.2f}\n")
    results.append(('Dynamic', summary2))
    
    # Scenario 3: Stochastic travel times
    print("Scenario 3: Stochastic travel times")
    print("-" * 70)
    env3 = DSCVRPTWenv(
        data=data, vehicle_num=3, vehicle_capacity=100,
        speed=1.0, stochastic_factor=0.2, dynamic_ratio=0.0
    )
    state = env3.reset()
    for _ in range(100):
        if env3.done:
            break
        action = simple_greedy_policy(env3, state)
        if action is None:
            break
        state, _, _, _ = env3.step(action)
    
    summary3 = env3.get_solution_summary()
    print(f"Result: {summary3['served_customers']}/{summary3['total_customers']} customers, "
          f"Distance: {summary3['total_distance']:.2f}\n")
    results.append(('Stochastic', summary3))
    
    # Print comparison table
    print(f"\n{'='*70}")
    print(f"COMPARISON TABLE")
    print(f"{'='*70}")
    print(f"{'Scenario':<20} {'Service Rate':<20} {'Distance':<20}")
    print("-" * 70)
    for name, summary in results:
        print(f"{name:<20} {summary['service_rate']*100:>18.1f}% {summary['total_distance']:>19.2f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    np.random.seed(42)
    
    print(f"\n{'#'*70}")
    print(f"# DSCVRPTW ENVIRONMENT DEMO")
    print(f"{'#'*70}\n")
    
    # Run sample episode
    print("PART 1: Run episode with 30 customers")
    print("="*70 + "\n")
    
    env, summary = run_episode(
        data_path='../data_dvrp/30_Customer/h30d10.csv',
        vehicle_num=3,
        max_steps=200,
        verbose=True
    )
    
    # Compare scenarios
    print("\n\nPART 2: Compare different scenarios")
    print("="*70)
    compare_scenarios()
    
    print("\n\u2713 Demo completed!")
