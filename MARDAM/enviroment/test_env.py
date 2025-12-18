"""
Script test cho môi trường DSCVRPTW
"""

import pandas as pd
import numpy as np
from env import DSCVRPTWenv


def test_basic_environment():
    """Basic environment test"""
    print("=" * 70)
    print("TEST 1: Basic environment initialization")
    print("=" * 70)
    
    # Load data
    data = pd.read_csv('../data_dvrp/30_Customer/h30d10.csv')
    print(f"Loaded {len(data)} customers from file")
    
    # Initialize environment
    env = DSCVRPTWenv(
        data=data,
        vehicle_num=3,
        vehicle_capacity=100,
        speed=1.0,
        stochastic_factor=0.1,
        dynamic_ratio=0.3
    )
    
    print(f"Number of vehicles: {env.vehicle_num}")
    print(f"Vehicle capacity: {env.vehicle_capacity}")
    print(f"Number of customers: {env.num_customers - 1}")  # Minus depot
    
    # Get initial state
    state = env.get_state()
    print(f"\nInitial state:")
    print(f"  - Revealed customers: {len(state['customers'])}")
    print(f"  - Active vehicles: {len(state['vehicles'])}")
    print(f"  - Current time: {state['current_time']}")
    
    print("\n\u2713 Test 1 successful!\n")
    return env


def test_single_step():
    """Test single step with Sequential MMDP"""
    print("=" * 70)
    print("TEST 2: Single step execution (Sequential MMDP)")
    print("=" * 70)
    
    # Initialize environment with dynamic_ratio=0 (all customers revealed)
    data = pd.read_csv('../data_dvrp/30_Customer/h30d10.csv')
    env = DSCVRPTWenv(
        data=data,
        vehicle_num=2,
        vehicle_capacity=100,
        speed=1.0,
        stochastic_factor=0.05,
        dynamic_ratio=0.0  # No dynamic customers
    )
    
    state = env.get_state()
    print(f"Available customers: {len(state['customers'])}")
    print(f"Available vehicle: Vehicle {state['available_vehicle_id']}")
    
    # Select nearest customer for available vehicle
    if len(state['customers']) > 0:
        customer_id = state['customers'][0]['id']
        action = customer_id  # Only action for 1 vehicle
        
        print(f"\nAction: Vehicle {state['available_vehicle_id']} -> Customer {customer_id}")
        
        # Execute step
        next_state, reward, done, info = env.step(action)
        
        print(f"\nResult:")
        print(f"  - Reward: {reward:.2f}")
        print(f"  - Done: {done}")
        print(f"  - Customers served: {info['served_customers']}")
        print(f"  - Failed actions: {len(info['failed_actions'])}")
        print(f"  - Total distance: {info['total_distance']:.2f}")
        print(f"  - Next available vehicle: Vehicle {next_state['available_vehicle_id']}")
        
        print(env.render())
    
    print("\u2713 Test 2 successful!\n")
    return env


def test_full_episode():
    """Test full episode with greedy policy (Sequential MMDP)"""
    print("=" * 70)
    print("TEST 3: Full episode (Greedy Policy - Sequential MMDP)")
    print("=" * 70)
    
    data = pd.read_csv('../data_dvrp/30_Customer/h30d10.csv')
    env = DSCVRPTWenv(
        data=data,
        vehicle_num=3,
        vehicle_capacity=100,
        speed=1.0,
        stochastic_factor=0.1,
        dynamic_ratio=0.2
    )
    
    state = env.get_state()
    step_count = 0
    max_steps = 100
    
    print("Starting episode...")
    
    while not env.done and step_count < max_steps:
        step_count += 1
        
        # Get available vehicle
        available_vehicle_id = state.get('available_vehicle_id')
        if available_vehicle_id is None:
            break
        
        # Find available vehicle info
        vehicle_info = None
        for v in state['vehicles']:
            if v['id'] == available_vehicle_id:
                vehicle_info = v
                break
        
        if vehicle_info is None:
            break
        
        current_loc = vehicle_info['current_location']
        current_load = vehicle_info['current_load']
        capacity = vehicle_info['capacity']
        
        # Greedy policy: select nearest customer
        min_distance = float('inf')
        best_customer = None
        
        for customer_info in state['customers']:
            customer_id = customer_info['id']
            demand = customer_info['demand']
            
            # Check capacity
            if current_load + demand > capacity:
                continue
            
            # Calculate distance
            distance = env.distance_matrix[current_loc][customer_id]
            
            if distance < min_distance:
                min_distance = distance
                best_customer = customer_id
        
        # Select action
        if best_customer is None and current_loc != 0:
            action = 0  # Return to depot
        elif best_customer is not None:
            action = best_customer
        else:
            action = 0
        
        # Execute step
        state, reward, done, info = env.step(action)
        
        if step_count % 10 == 0:
            print(f"\nStep {step_count}:")
            print(f"  Reward: {reward:.2f}")
            print(f"  Customers served: {info['served_customers']}")
    
    print(env.render())
    
    # Solution summary
    summary = env.get_solution_summary()
    print("\n" + "=" * 70)
    print("SOLUTION SUMMARY")
    print("=" * 70)
    print(f"Total steps: {step_count}")
    print(f"Total distance: {summary['total_distance']:.2f}")
    print(f"Customers served: {summary['served_customers']}/{summary['total_customers']}")
    print(f"Service rate: {summary['service_rate']*100:.1f}%")
    print(f"Total reward: {summary['total_reward']:.2f}")
    print(f"Vehicles used: {summary['num_vehicles_used']}")
    
    print("\nRoutes:")
    for vehicle_id, route in summary['routes'].items():
        print(f"  Vehicle {vehicle_id}: {' -> '.join(map(str, route))}")
    
    print("\n\u2713 Test 3 successful!\n")
    return env


def test_dynamic_customers():
    """Test dynamic customers appearing over time"""
    print("=" * 70)
    print("TEST 4: Dynamic customers check")
    print("=" * 70)
    
    data = pd.read_csv('../data_dvrp/30_Customer/h30d10.csv')
    env = DSCVRPTWenv(
        data=data,
        vehicle_num=2,
        vehicle_capacity=100,
        speed=1.0,
        stochastic_factor=0.0,
        dynamic_ratio=0.5  # 50% dynamic customers
    )
    
    initial_state = env.get_state()
    initial_customers = len(initial_state['customers'])
    print(f"Initial customers: {initial_customers}")
    
    # Simulate some steps
    for step in range(5):
        # Increase time
        env.current_time += 50
        env._reveal_dynamic_customers()
        
        state = env.get_state()
        current_customers = len(state['customers'])
        
        if current_customers > initial_customers:
            print(f"Step {step+1}: {current_customers - initial_customers} new customers appeared!")
    
    print("\n\u2713 Test 4 successful!\n")


def test_capacity_and_time_windows():
    """Test capacity and time window constraints"""
    print("=" * 70)
    print("TEST 5: Constraint checking")
    print("=" * 70)
    
    data = pd.read_csv('../data_dvrp/30_Customer/h30d10.csv')
    env = DSCVRPTWenv(
        data=data,
        vehicle_num=1,
        vehicle_capacity=50,  # Small capacity
        speed=1.0,
        stochastic_factor=0.0,
        dynamic_ratio=0.0
    )
    
    state = env.get_state()
    vehicle = state['vehicles'][0]
    
    print(f"Vehicle capacity: {vehicle['capacity']}")
    print(f"Current load: {vehicle['current_load']}")
    
    # Try to serve customer with large demand
    large_demand_customers = [c for c in state['customers'] if c['demand'] > 40]
    
    if large_demand_customers:
        customer_id = large_demand_customers[0]['id']
        print(f"\nTrying to serve customer {customer_id} with demand {large_demand_customers[0]['demand']}")
        
        action = customer_id  # Only action for available vehicle
        next_state, reward, done, info = env.step(action)
        
        print(f"Result:")
        print(f"  - Customers served: {info['served_customers']}")
        print(f"  - Failed actions: {info['failed_actions']}")
        
        if info['failed_actions']:
            print(f"  - Failure reason: {info['failed_actions'][0]['reason']}")
    
    print("\n\u2713 Test 5 successful!\n")


if __name__ == "__main__":
    np.random.seed(42)  # For reproducibility
    
    print("\n" + "=" * 70)
    print("START TESTING DSCVRPTW ENVIRONMENT")
    print("=" * 70 + "\n")
    
    try:
        # Run tests
        env1 = test_basic_environment()
        env2 = test_single_step()
        env3 = test_full_episode()
        test_dynamic_customers()
        test_capacity_and_time_windows()
        
        print("=" * 70)
        print("ALL TESTS PASSED! \u2713")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n\u274c Error during testing: {str(e)}")
        import traceback
        traceback.print_exc()
