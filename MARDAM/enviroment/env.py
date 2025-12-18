import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
from dataclasses import dataclass


@dataclass
class Customer:
    """Đại diện cho một khách hàng trong bài toán DSCVRPTW"""
    id: int
    x: float
    y: float
    demand: int
    open_time: float
    close_time: float
    service_time: float
    arrival_time: float = 0.0  # Thời gian khách hàng xuất hiện (dynamic)
    is_revealed: bool = False  # Khách hàng đã được tiết lộ chưa
    is_served: bool = False    # Khách hàng đã được phục vụ chưa
    
    
@dataclass
class Vehicle:
    """Đại diện cho một xe trong đội xe"""
    id: int
    capacity: int
    current_load: int = 0
    current_location: int = 0  # ID của khách hàng/depot hiện tại
    current_time: float = 0.0
    route: List[int] = None
    total_distance: float = 0.0
    is_active: bool = True
    
    def __post_init__(self):
        if self.route is None:
            self.route = [0]  # Bắt đầu từ depot
    
    def has_capacity(self, demand: int) -> bool:
        """Kiểm tra xe còn đủ sức chứa không"""
        return (self.current_load + demand) <= self.capacity
    
    def can_reach_in_time(self, customer: Customer, travel_time: float) -> bool:
        """Kiểm tra xe có thể đến khách hàng trong time window không"""
        arrival_time = self.current_time + travel_time
        return arrival_time <= customer.close_time


class DSCVRPTWenv:
    """
    Môi trường cho bài toán Dynamic and Stochastic Capacitated Vehicle Routing Problem with Time Windows
    
    Đặc điểm:
    - Dynamic: Khách hàng xuất hiện theo thời gian
    - Stochastic: Thời gian di chuyển có yếu tố ngẫu nhiên
    - Capacitated: Xe có giới hạn tải trọng
    - Time Windows: Mỗi khách hàng có khung thời gian phục vụ
    """
    
    def __init__(self, 
                 data: pd.DataFrame, 
                 vehicle_num: int,
                 vehicle_capacity: int = 100,
                 speed: float = 1.0,
                 stochastic_factor: float = 0.1,
                 dynamic_ratio: float = 0.5):
        """
        Args:
            data: DataFrame chứa thông tin khách hàng (x, y, demand, open, close, time)
            vehicle_num: Số lượng xe trong đội
            vehicle_capacity: Sức chứa của mỗi xe
            speed: Tốc độ di chuyển trung bình
            stochastic_factor: Hệ số ngẫu nhiên cho thời gian di chuyển (0-1)
            dynamic_ratio: Tỷ lệ khách hàng động (xuất hiện sau khi bắt đầu)
        """
        self.data = data
        self.vehicle_num = vehicle_num
        self.vehicle_capacity = vehicle_capacity
        self.speed = speed
        self.stochastic_factor = stochastic_factor
        self.dynamic_ratio = dynamic_ratio
        
        # Trạng thái môi trường (khởi tạo trước)
        self.current_time = 0.0
        self.max_time = self.data['close'].max()
        self.total_reward = 0.0
        self.done = False
        
        # Khởi tạo các thành phần
        self._init_customers()
        self._init_vehicles()
        self._init_distance_matrix()
        
    def _init_customers(self):
        """Khởi tạo danh sách khách hàng từ data"""
        self.customers = []
        
        for idx, row in self.data.iterrows():
            # Xác định thời gian xuất hiện cho khách hàng động
            arrival_time = 0.0
            is_revealed = True
            
            if idx > 0:  # Bỏ qua depot (idx=0)
                if np.random.random() < self.dynamic_ratio:
                    # Khách hàng động - xuất hiện ngẫu nhiên trong khoảng thời gian
                    arrival_time = np.random.uniform(0, self.max_time * 0.5)
                    is_revealed = False
            
            customer = Customer(
                id=idx,
                x=row['x'],
                y=row['y'],
                demand=int(row['demand']),
                open_time=row['open'],
                close_time=row['close'],
                service_time=row['time'],
                arrival_time=arrival_time,
                is_revealed=is_revealed
            )
            self.customers.append(customer)
        
        self.num_customers = len(self.customers)
        
    def _init_vehicles(self):
        """Khởi tạo đội xe"""
        self.vehicles = [
            Vehicle(
                id=i,
                capacity=self.vehicle_capacity
            ) for i in range(self.vehicle_num)
        ]
        
    def _init_distance_matrix(self):
        """Tính toán ma trận khoảng cách Euclidean giữa các điểm"""
        n = self.num_customers
        self.distance_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    dx = self.customers[i].x - self.customers[j].x
                    dy = self.customers[i].y - self.customers[j].y
                    self.distance_matrix[i][j] = np.sqrt(dx**2 + dy**2)
    
    def _calculate_travel_time(self, from_loc: int, to_loc: int) -> float:
        """
        Tính thời gian di chuyển với yếu tố ngẫu nhiên (stochastic)
        
        Args:
            from_loc: Vị trí xuất phát (customer ID)
            to_loc: Vị trí đích (customer ID)
            
        Returns:
            Thời gian di chuyển (có yếu tố ngẫu nhiên)
        """
        base_time = self.distance_matrix[from_loc][to_loc] / self.speed
        
        # Thêm yếu tố ngẫu nhiên
        noise = np.random.normal(0, self.stochastic_factor)
        stochastic_time = base_time * (1 + noise)
        
        return max(0, stochastic_time)  # Đảm bảo không âm
    
    def _reveal_dynamic_customers(self):
        """Tiết lộ các khách hàng động khi đến thời gian xuất hiện"""
        for customer in self.customers:
            if not customer.is_revealed and customer.arrival_time <= self.current_time:
                customer.is_revealed = True
    
    def _get_available_vehicle(self) -> Vehicle:
        """
        Lấy xe available sớm nhất (Sequential MMDP)
        Xe available là xe có current_time thấp nhất
        """
        active_vehicles = [v for v in self.vehicles if v.is_active]
        if not active_vehicles:
            return None
        
        # Trả về xe có thời gian hiện tại nhỏ nhất (available sớm nhất)
        return min(active_vehicles, key=lambda v: v.current_time)
    
    def get_state(self) -> Dict:
        """
        Lấy trạng thái hiện tại của môi trường (Sequential MMDP)
        
        Returns:
            Dictionary chứa thông tin trạng thái:
            - customers_info: Thông tin các khách hàng
            - vehicles_info: Thông tin các xe
            - available_vehicle_id: ID của xe available (được phép hành động)
            - time: Thời gian hiện tại
            - distance_matrix: Ma trận khoảng cách
        """
        # Thông tin khách hàng (chỉ những khách đã revealed và chưa served, bỏ qua depot)
        customers_info = []
        for c in self.customers:
            if c.id == 0:  # Bỏ qua depot
                continue
            if c.is_revealed and not c.is_served:
                customers_info.append({
                    'id': c.id,
                    'x': c.x,
                    'y': c.y,
                    'demand': c.demand,
                    'open_time': c.open_time,
                    'close_time': c.close_time,
                    'service_time': c.service_time
                })
        
        # Thông tin xe
        vehicles_info = []
        for v in self.vehicles:
            if v.is_active:
                vehicles_info.append({
                    'id': v.id,
                    'capacity': v.capacity,
                    'current_load': v.current_load,
                    'current_location': v.current_location,
                    'current_time': v.current_time,
                    'route': v.route.copy()
                })
        
        # Lấy xe available (Sequential MMDP)
        available_vehicle = self._get_available_vehicle()
        available_vehicle_id = available_vehicle.id if available_vehicle else None
        
        return {
            'customers': customers_info,
            'vehicles': vehicles_info,
            'available_vehicle_id': available_vehicle_id,  # Chỉ xe này được hành động
            'current_time': self.current_time,
            'distance_matrix': self.distance_matrix,
            'num_remaining_customers': len(customers_info)
        }
    
    def step(self, action: int) -> Tuple[Dict, float, bool, Dict]:
        """
        Thực hiện một bước trong môi trường (Sequential MMDP)
        Mỗi bước chỉ một xe available được phép hành động
        
        Args:
            action: customer_id - hành động của xe available hiện tại
                   action = 0: Quay về depot
                   action > 0: Phục vụ khách hàng có ID tương ứng
            
        Returns:
            next_state: Trạng thái tiếp theo
            reward: Phần thưởng
            done: Môi trường kết thúc chưa
            info: Thông tin bổ sung
        """
        info = {
            'served_customers': [],
            'failed_actions': [],
            'total_distance': 0.0,
            'vehicle_id': None
        }
        
        # Tiết lộ các khách hàng động mới tại thời điểm hiện tại
        self._reveal_dynamic_customers()
        
        # Lấy xe available (Sequential MMDP)
        vehicle = self._get_available_vehicle()
        
        if vehicle is None:
            # Không có xe nào available
            self.done = True
            return self.get_state(), 0.0, self.done, info
        
        info['vehicle_id'] = vehicle.id
        customer_id = action
        
        # Xe quay về depot
        if customer_id == 0:
            if vehicle.current_location != 0:
                self._return_to_depot(vehicle)
                info['total_distance'] = self.distance_matrix[vehicle.current_location][0]
            # Nếu đã ở depot và action=0, không làm gì (idle)
        else:
            # Kiểm tra tính hợp lệ của hành động
            if customer_id >= self.num_customers:
                info['failed_actions'].append({
                    'vehicle': vehicle.id,
                    'customer': customer_id,
                    'reason': 'invalid_customer_id'
                })
            else:
                customer = self.customers[customer_id]
                
                # Kiểm tra các ràng buộc
                if not customer.is_revealed:
                    info['failed_actions'].append({
                        'vehicle': vehicle.id,
                        'customer': customer_id,
                        'reason': 'customer_not_revealed'
                    })
                elif customer.is_served:
                    info['failed_actions'].append({
                        'vehicle': vehicle.id,
                        'customer': customer_id,
                        'reason': 'already_served'
                    })
                elif not vehicle.has_capacity(customer.demand):
                    info['failed_actions'].append({
                        'vehicle': vehicle.id,
                        'customer': customer_id,
                        'reason': 'insufficient_capacity'
                    })
                else:
                    # Tính thời gian di chuyển (stochastic)
                    travel_time = self._calculate_travel_time(vehicle.current_location, customer_id)
                    
                    if not vehicle.can_reach_in_time(customer, travel_time):
                        info['failed_actions'].append({
                            'vehicle': vehicle.id,
                            'customer': customer_id,
                            'reason': 'time_window_violation'
                        })
                    else:
                        # Thực hiện phục vụ khách hàng
                        self._serve_customer(vehicle, customer, travel_time)
                        info['served_customers'].append(customer_id)
                        info['total_distance'] = self.distance_matrix[vehicle.current_location][customer_id]
        
        # Cập nhật thời gian môi trường đến xe available tiếp theo
        self._update_time()
        
        # Tính reward
        reward = self._get_reward(info)
        self.total_reward += reward
        
        # Kiểm tra điều kiện kết thúc
        self.done = self._check_done()
        
        # Lấy trạng thái mới
        next_state = self.get_state()
        
        return next_state, reward, self.done, info
    
    def _serve_customer(self, vehicle: Vehicle, customer: Customer, travel_time: float):
        """Xe phục vụ khách hàng"""
        # Lấy vị trí trước đó để tính khoảng cách
        prev_location = vehicle.current_location
        
        # Cập nhật thời gian
        arrival_time = vehicle.current_time + travel_time
        start_service_time = max(arrival_time, customer.open_time)
        
        # Cập nhật xe
        vehicle.current_location = customer.id
        vehicle.current_time = start_service_time + customer.service_time
        vehicle.current_load += customer.demand
        vehicle.route.append(customer.id)
        vehicle.total_distance += self.distance_matrix[prev_location][customer.id]
        
        # Đánh dấu khách hàng đã được phục vụ
        customer.is_served = True
    
    def _return_to_depot(self, vehicle: Vehicle):
        """Xe quay về depot"""
        if vehicle.current_location == 0:
            return  # Đã ở depot rồi
            
        prev_location = vehicle.current_location
        travel_time = self._calculate_travel_time(prev_location, 0)
        vehicle.current_time += travel_time
        vehicle.current_location = 0
        vehicle.current_load = 0  # Reset tải
        vehicle.route.append(0)
        vehicle.total_distance += self.distance_matrix[prev_location][0]
    
    def _update_time(self):
        """
        Cập nhật thời gian môi trường đến xe available tiếp theo (Sequential MMDP)
        Thời gian môi trường = thời gian của xe có current_time nhỏ nhất
        """
        available_vehicle = self._get_available_vehicle()
        if available_vehicle:
            self.current_time = available_vehicle.current_time
    
    def _get_reward(self, info: Dict) -> float:
        """
        Tính reward dựa trên:
        - Số khách hàng được phục vụ (+)
        - Tổng khoảng cách di chuyển (-)
        - Vi phạm ràng buộc (-)
        """
        reward = 0.0
        
        # Thưởng cho mỗi khách hàng được phục vụ
        reward += len(info['served_customers']) * 100
        
        # Phạt cho khoảng cách di chuyển
        reward -= info['total_distance'] * 0.1
        
        # Phạt cho các hành động thất bại
        reward -= len(info['failed_actions']) * 10
        
        return reward
    
    def _check_done(self) -> bool:
        """Kiểm tra môi trường có kết thúc không"""
        # Kết thúc nếu hết thời gian
        if self.current_time >= self.max_time:
            return True
        
        # Kết thúc nếu tất cả khách hàng đã được phục vụ
        all_served = all(c.is_served for c in self.customers[1:])  # Bỏ depot
        if all_served:
            return True
        
        # Kết thúc nếu không còn xe nào hoạt động
        no_active_vehicles = not any(v.is_active for v in self.vehicles)
        if no_active_vehicles:
            return True
        
        return False
    
    def reset(self) -> Dict:
        """Reset môi trường về trạng thái ban đầu"""
        self._init_customers()
        self._init_vehicles()
        self.current_time = 0.0
        self.total_reward = 0.0
        self.done = False
        
        return self.get_state()
    
    def render(self) -> str:
        """Display current state"""
        output = []
        output.append(f"\n{'='*60}")
        output.append(f"Current time: {self.current_time:.2f} / {self.max_time:.2f}")
        output.append(f"Total reward: {self.total_reward:.2f}")
        
        # Display available vehicle
        available_vehicle = self._get_available_vehicle()
        if available_vehicle:
            output.append(f"Available vehicle: Vehicle {available_vehicle.id} (t={available_vehicle.current_time:.2f})")
        
        output.append(f"\nVehicle status:")
        
        for v in self.vehicles:
            status = "[AVAILABLE]" if available_vehicle and v.id == available_vehicle.id else ""
            output.append(f"  Vehicle {v.id} {status}: Location={v.current_location}, "
                         f"Load={v.current_load}/{v.capacity}, "
                         f"Time={v.current_time:.2f}, "
                         f"Route={v.route}")
        
        served = sum(1 for c in self.customers[1:] if c.is_served)
        revealed = sum(1 for c in self.customers[1:] if c.is_revealed)
        output.append(f"\nCustomers: Served={served}, "
                     f"Revealed={revealed}, "
                     f"Total={len(self.customers)-1}")
        output.append(f"{'='*60}\n")
        
        return '\n'.join(output)
    
    def get_solution_summary(self) -> Dict:
        """Tóm tắt giải pháp cuối cùng"""
        total_distance = sum(v.total_distance for v in self.vehicles)
        served_customers = sum(1 for c in self.customers[1:] if c.is_served)
        total_customers = len(self.customers) - 1
        
        routes = {v.id: v.route for v in self.vehicles if len(v.route) > 1}
        
        return {
            'total_distance': total_distance,
            'served_customers': served_customers,
            'total_customers': total_customers,
            'service_rate': served_customers / total_customers if total_customers > 0 else 0,
            'total_reward': self.total_reward,
            'routes': routes,
            'num_vehicles_used': len(routes)
        }
