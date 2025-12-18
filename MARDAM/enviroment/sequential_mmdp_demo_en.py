"""
Detailed demo of how Sequential Multi-Agent MDP (sMMDP) works
Comparison with simultaneous multi-agent
"""

import pandas as pd
import numpy as np
from env import DSCVRPTWenv


def demo_sequential_mmdp():
    """Detailed Sequential MMDP demo"""
    
    print("\n" + "="*80)
    print("DEMO: SEQUENTIAL MULTI-AGENT MDP (sMMDP)")
    print("="*80 + "\n")
    
    # Load small data
    data = pd.read_csv('../data_dvrp/30_Customer/h30d10.csv')
    
    # Initialize environment with 2 vehicles
    env = DSCVRPTWenv(
        data=data,
        vehicle_num=2,
        vehicle_capacity=100,
        speed=1.0,
        stochastic_factor=0.0,  # Disable randomness for easy tracking
        dynamic_ratio=0.0        # All customers available
    )
    
    state = env.reset()
    
    print("Initial state:")
    print(f"  - Total customers: {len(state['customers'])}")
    print(f"  - Number of vehicles: {len(state['vehicles'])}")
    print(f"  - Environment time: {state['current_time']:.2f}")
    print()
    
    print("Vehicle information:")
    for v in state['vehicles']:
        status = " [AVAILABLE]" if v['id'] == state['available_vehicle_id'] else ""
        print(f"  Vehicle {v['id']}{status}: location={v['current_location']}, "
              f"time={v['current_time']:.2f}, load={v['current_load']}/{v['capacity']}")
    print()
    
    # Run first 10 steps and track details
    print("="*80)
    print("DETAILED FIRST 10 STEPS")
    print("="*80 + "\n")
    
    for step in range(1, 11):
        # Get available vehicle
        available_id = state['available_vehicle_id']
        
        if available_id is None:
            print("❌ No available vehicle!")
            break
        
        # Get available vehicle info
        vehicle_info = [v for v in state['vehicles'] if v['id'] == available_id][0]
        
        print(f"📍 STEP {step}:")
        print(f"  Environment time: {state['current_time']:.2f}")
        print(f"  Available vehicle: Vehicle {available_id} (location={vehicle_info['current_location']}, "
              f"load={vehicle_info['current_load']}/{vehicle_info['capacity']})")
        
        # Select nearest customer (greedy)
        current_loc = vehicle_info['current_location']
        min_distance = float('inf')
        best_customer = None
        
        for customer in state['customers']:
            cid = customer['id']
            if cid == 0:  # Skip depot
                continue
            distance = env.distance_matrix[current_loc][cid]
            if distance < min_distance:
                min_distance = distance
                best_customer = cid
        
        if best_customer is None:
            action = 0  # Return to depot
            print(f"  ➡️  Action: Vehicle {available_id} returns to DEPOT")
        else:
            action = best_customer
            print(f"  ➡️  Action: Vehicle {available_id} -> Customer {action} (distance: {min_distance:.2f})")
        
        # Execute action
        next_state, reward, done, info = env.step(action)
        
        if info['served_customers']:
            print(f"  ✅ Successfully served: {info['served_customers']}")
        if info['failed_actions']:
            print(f"  ❌ Failed: {info['failed_actions'][0]['reason']}")
        
        print(f"  💰 Reward: {reward:.2f}")
        
        # Show vehicle status after execution
        print(f"  Vehicle status:")
        for v in next_state['vehicles']:
            status = " [NEXT AVAILABLE]" if v['id'] == next_state['available_vehicle_id'] else ""
            print(f"    Vehicle {v['id']}{status}: location={v['current_location']}, "
                  f"time={v['current_time']:.2f}, load={v['current_load']}/{v['capacity']}")
        
        print()
        
        state = next_state
        
        if done:
            print("🏁 Episode finished!")
            break
    
    print("\n" + "="*80)
    print("EXPLANATION OF SEQUENTIAL MMDP")
    print("="*80)
    print("""
1. ONLY 1 VEHICLE DECIDES PER STEP:
   - At each time step, only the "available" vehicle (ready earliest) takes action
   - Other vehicles are busy (moving or serving)

2. TIME PROGRESSES BY VEHICLE:
   - After available vehicle executes action and completes
   - Environment time jumps to the next available vehicle's time
   - NOT uniform clock time!

3. AVAILABLE VEHICLE = VEHICLE WITH SMALLEST current_time:
   - Vehicle 0: time=10, Vehicle 1: time=5  => Vehicle 1 available
   - After Vehicle 1 serves => time=15 => Vehicle 0 available next
   - Alternating between vehicles like this

4. BENEFITS:
   - Reduces action space (1 vehicle instead of all)
   - Avoids conflicts (2 vehicles choosing same customer)
   - Matches reality (vehicles decide when free)
   - Suitable for Attention Mechanism
    """)


def compare_sequential_vs_simultaneous():
    """Compare Sequential vs Simultaneous decision making"""
    
    print("\n" + "="*80)
    print("COMPARISON: SEQUENTIAL vs SIMULTANEOUS")
    print("="*80 + "\n")
    
    print("┌─────────────────────────┬───────────────────────────┬──────────────────────────┐")
    print("│ Feature                 │ Sequential (sMMDP)        │ Simultaneous             │")
    print("├─────────────────────────┼───────────────────────────┼──────────────────────────┤")
    print("│ Agents deciding/step    │ 1 (available vehicle)     │ All at once              │")
    print("│ Action space            │ int (customer_id)         │ Dict {v_id: c_id}        │")
    print("│ Time progression        │ Jump by vehicle           │ Uniform clock time       │")
    print("│ Coordination            │ Natural (sequential)      │ Requires mechanism       │")
    print("│ Conflict                │ None                      │ Possible                 │")
    print("│ Complexity              │ Lower                     │ Higher                   │")
    print("│ Realistic               │ High                      │ Medium                   │")
    print("└─────────────────────────┴───────────────────────────┴──────────────────────────┘")
    
    print("\nEXAMPLE:")
    print("\n1️⃣  SEQUENTIAL (sMMDP):")
    print("    Step 1: Vehicle 0 (t=0) available → choose customer 5 → t=10")
    print("    Step 2: Vehicle 1 (t=0) available → choose customer 3 → t=8")
    print("    Step 3: Vehicle 1 (t=8) available → choose customer 7 → t=15")
    print("    Step 4: Vehicle 0 (t=10) available → choose customer 2 → t=18")
    print("    ...")
    
    print("\n2️⃣  SIMULTANEOUS:")
    print("    Step 1 (t=0): {Vehicle 0 → 5, Vehicle 1 → 3} (both decide together)")
    print("    Step 2 (t=1): {Vehicle 0 → 2, Vehicle 1 → 7}")
    print("    Step 3 (t=2): {Vehicle 0 → wait, Vehicle 1 → 4}")
    print("    ...")
    
    print("\n💡 CONCLUSION:")
    print("    - sMMDP better suits VRP (decision when vehicle is free)")
    print("    - sMMDP easier to train (smaller action space)")
    print("    - sMMDP is MARDAM's choice!")


def visualize_time_progression():
    """Illustrate how time progresses in sMMDP"""
    
    print("\n" + "="*80)
    print("ILLUSTRATION: TIME PROGRESSION IN sMMDP")
    print("="*80 + "\n")
    
    print("Example with 3 vehicles:\n")
    
    print("Time  │ Vehicle 0     │ Vehicle 1     │ Vehicle 2     │ Available │ Action")
    print("──────┼───────────────┼───────────────┼───────────────┼───────────┼─────────────")
    
    steps = [
        (0, "depot (t=0)", "depot (t=0)", "depot (t=0)", "Veh 0", "Veh 0 → C 5"),
        (0, "→ C 5", "depot (t=0)", "depot (t=0)", "Veh 1", "Veh 1 → C 3"),
        (0, "→ C 5", "→ C 3", "depot (t=0)", "Veh 2", "Veh 2 → C 7"),
        (12, "→ C 5", "C 3 (t=12)", "→ C 7", "Veh 1", "Veh 1 → C 9"),
        (15, "depot (t=15)", "→ C 9", "→ C 7", "Veh 0", "Veh 0 → C 2"),
    ]
    
    for t, v0, v1, v2, avail, action in steps:
        print(f"  {t:2d}  │ {v0:13s} │ {v1:13s} │ {v2:13s} │ {avail:9s} │ {action}")
    
    print("\n📌 NOTE:")
    print("   - Each row = 1 decision step (NOT 1 second!)")
    print("   - Time jumps to next available vehicle")
    print("   - Available vehicle = vehicle with smallest current_time")
    print("   - Other vehicles are 'busy' during that time")


if __name__ == "__main__":
    np.random.seed(42)
    
    # Demo Sequential MMDP
    demo_sequential_mmdp()
    
    # Comparison
    compare_sequential_vs_simultaneous()
    
    # Visualize time
    visualize_time_progression()
    
    print("\n" + "="*80)
    print("🎓 LEARNED FROM MARDAM")
    print("="*80)
    print("""
Sequential Multi-Agent MDP (sMMDP) is an important contribution of MARDAM:

1. ACCURATELY models VRP nature:
   - Vehicles decide when completing work (available)
   - Not uniform clock time

2. Reduces complexity:
   - Action space: O(n) instead of O(n^m) with m vehicles
   - Much easier to train

3. Fully observable but decentralized:
   - Training: access entire state (CTDE)
   - Execution: each vehicle decides independently

4. Suitable for Attention Mechanism:
   - Focus on available vehicle
   - Attention over customers
   - Attention over other vehicles (coordination)

5. Generalization capability:
   - Learned policy can apply to different numbers of vehicles
   - Not dependent on specific vehicle order
    """)
    
    print("\n✅ Read more: https://theses.hal.science/tel-03098433/")
