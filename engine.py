# sim engine by jerry

from collections.abc import Sequence
import math
import sys
from time import sleep, time

from numpy import linalg
import pygame
from shapely.affinity import rotate, translate
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

pygame.init()
FONT = pygame.font.Font("MONACO.TTF", 13)
FONTS = [pygame.font.Font("MONACO.TTF", s) for s in range(0, 300)]


def vector2magnitude(p1: Sequence[float], p2: Sequence[float]) -> float:
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5


def add_vecs(vecs: Sequence[Sequence[float]]) -> list[float]:
    s = [0.0, 0.0]
    for vec in vecs:
        s[0] += vec[0]
        s[1] += vec[1]
    return s


def spring_wave(
    p1: Sequence[float],
    p2: Sequence[float],
    balance_point: float,
    num_points=300,
    amplitude=5.0,
    frequency=10.0,
) -> list[list[float]]:
    # data points of a spring between two points

    # Calculate the vector from p1 to p2
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    distance = math.sqrt(dx**2 + dy**2)

    # Calculate the unit vector along the line from p1 to p2
    if distance > 0:
        unit_dx = dx / distance
        unit_dy = dy / distance
    else:
        unit_dx = 0
        unit_dy = 0

    # Calculate the perpendicular unit vector
    perp_unit_dx = -unit_dy
    perp_unit_dy = unit_dx

    # Amplitude and frequency of the sinusoidal wave
    # You can adjust this to change the "width" of the spring
    # max: this part no longer exists since it was hard coded, all attribues are now moved to the class Spring
    # You can adjust this to change the number of coils

    points: list[list[float]] = [None] * num_points  # type: ignore
    for i in range(num_points):
        # Interpolate along the line from p1 to p2
        t = i / (num_points - 1)
        current_x = p1[0] + t * dx
        current_y = p1[1] + t * dy

        # Add the sinusoidal displacement perpendicular to the line
        displacement = amplitude * math.sin(frequency * t * 2 * math.pi)
        current_x += displacement * perp_unit_dx
        current_y += displacement * perp_unit_dy

        points[i] = [current_x, current_y]

    return points


def rope_curve(p1, p2, length, num_points=300) -> list[list[float]]:
    # data points of a catenary curve of fixed length between two points

    def solve_for_A(r):
        # Initial guess for A
        if r < 3:
            a0 = math.sqrt(6 * (r - 1))
        else:
            a0 = math.log(2 * r) + math.log(math.log(2 * r))

        a = a0
        tolerance = 1e-10
        max_iterations = 100
        for _ in range(max_iterations):
            sinh_A = math.sinh(a)
            f = sinh_A / a - r
            if abs(f) < tolerance:
                break
            # Newton-Raphson update
            f_prime = (a * math.cosh(a) - sinh_A) / a**2
            a = a - f / f_prime

        return a

    # Ensure the points are ordered from left to right
    if p1[0] > p2[0]:
        p1, p2 = p2, p1

    # Invert y-coordinates for standard system calculations
    standard_y1 = -p1[1]
    standard_y2 = -p2[1]

    dx = p2[0] - p1[0]
    dy = standard_y2 - standard_y1  # dy in standard system (y increases upward)

    if length**2 <= dx**2 + dy**2:
        # Not enough length to form a catenary; return straight line
        points: list[list[float]] = [None] * num_points  # type: ignore
        for i in range(num_points):
            t = i / (num_points - 1)
            x = p1[0] + dx * t
            y = p1[1] + (p2[1] - p1[1]) * t  # Original Pygame y
            points[i] = [x, y]
        return points

    # Compute r for solving A
    r = math.sqrt(length**2 - dy**2) / dx

    # Solve r = sinh(A)/A for A using Newton-Raphson
    A = solve_for_A(r)

    # Compute parameters a, b, c in standard system
    a = dx / (2 * A)
    b = (p1[0] + p2[0]) / 2 - a * math.atanh(dy / length)
    c = (standard_y1 + standard_y2) / 2 - length / (2 * math.tanh(A))

    # Generate points along the catenary curve
    points: list[list[float]] = [None] * num_points  # type: ignore
    for i in range(num_points):
        t = i / (num_points - 1)
        x = p1[0] + dx * t
        y_standard = a * math.cosh((x - b) / a) + c
        y_pygame = -y_standard  # Invert y for Pygame's coordinate system
        points[i] = [x, y_pygame]

    return points


class Entity:
    shape: Polygon
    velocity: list[float]
    force_cache: dict[str, list[Sequence[float]]]
    force_dir_idx: dict[tuple[str, float, float], int]
    mass: float
    static_friction_coefficient: float
    kinetic_friction_coefficient: float

    def __init__(
        self,
        shape: Polygon,
        mass: float,
        static_friction_coefficient: float,
        kinetic_friction_coefficient: float,
    ):
        self.shape = shape
        self.rotation = 0
        self.shape = shape
        self.velocity = [0, 0]
        self.mass = max(mass, 1)
        self.clear_force_cache()
        self.static_friction_coefficient = static_friction_coefficient
        self.kinetic_friction_coefficient = kinetic_friction_coefficient

    def set_precision(self, decimal_places: int, zero_threshold: float):
        if linalg.norm(self.velocity) < zero_threshold:
            return [0, 0]
        else:
            return [round(v, decimal_places) for v in self.velocity]

    def move(self, dt: float):
        # vel = self.set_precision(decimal_places=3, zero_threshold=5)
        # vel = self.set_precision(decimal_places=1, zero_threshold=0)
        vel = self.velocity
        self.shape = translate(self.shape, vel[0] * dt, vel[1] * dt)

    def vertexes(self) -> list[tuple[float, ...]]:
        return list(self.shape.exterior.coords)

    def get_net_force(self) -> list[float]:
        net_force: list[float] = [0, 0]
        for t, sub_components in self.force_cache.items():
            if t[0] == "*":
                # lable force, ignore
                continue
            # a = F / m
            for component in sub_components:
                net_force[0] += component[0]
                net_force[1] += component[1]
        return net_force

    def express_forces(self, dt: float):
        net_force = self.get_net_force()
        self.velocity[0] += net_force[0] * dt / self.mass
        self.velocity[1] += net_force[1] * dt / self.mass

    def load_force(self, name: str, vec: Sequence[float]):
        length: float = linalg.norm(vec)  # type: ignore
        if length == 0:
            normalized = [0, 0]
        else:
            normalized = [vec[0] / length, vec[1] / length]
        try:
            idx = self.force_dir_idx[(name, normalized[0], normalized[1])]
            original = self.force_cache[name][idx]
            self.force_cache[name][idx] = [original[0] + vec[0], original[1] + vec[1]]
        except KeyError:
            self.force_cache[name].append(vec)
            self.force_dir_idx[(name, normalized[0], normalized[1])] = (
                len(self.force_cache[name]) - 1
            )

    def clear_force_cache(self):
        self.force_cache = {
            "gravity": [],
            "normal_force": [],
            "friction": [],
            "*fn_noV": [],
            "spring": [],
            "tension": [],
        }
        self.force_dir_idx = {}

    def rotate_shape(self, degrees):
        self.rotation = degrees % 360
        self.shape = rotate(
            self.shape,
            -degrees,
            origin="centroid",
        )


class Static_entity(Entity):
    def __init__(
        self,
        shape: Polygon,
        mass: float,
        static_friction_coefficient: float,
        kinetic_friction_coefficient: float,
    ):
        super().__init__(
            shape,
            mass,
            static_friction_coefficient,
            kinetic_friction_coefficient,
        )
        self.mass = float("inf")

    def move(self, dt: float): ...
    def express_forces(self, dt): ...
    def load_force(self, name: str, vec: Sequence[float]): ...


class StaticSolid(Static_entity):
    def __init__(self, shape: Polygon):
        super().__init__(
            shape=shape,
            # mass=float("inf"),
            mass=114514,
            static_friction_coefficient=0.6,
            kinetic_friction_coefficient=0.4,
        )

    def rotate_shape(self, degrees):
        self.rotation = degrees % 360
        self.shape = rotate(self.shape, -degrees, origin="centroid")


class Rope:
    lr: list[Entity | Static_entity]
    length: float

    def __init__(self, l: Entity | Static_entity, r: Entity | Static_entity, length):
        self.lr = [l, r]
        self.length = length

    def apply_tension_force(self, dt):
        xy1 = self.lr[0].shape.centroid.coords[0]
        xy2 = self.lr[1].shape.centroid.coords[0]
        dist = vector2magnitude(xy1, xy2)

        if dist < self.length:
            return

        extended = dist - self.length

        tension_vector = [(xy1[0] - xy2[0]) / dist, (xy1[1] - xy2[1]) / dist]
        if tension_vector == (0, 0):
            return

        relative_velocity = (
            self.lr[0].velocity[0] - self.lr[1].velocity[0]
        ) * tension_vector[0] + (
            self.lr[0].velocity[1] - self.lr[1].velocity[1]
        ) * tension_vector[
            1
        ]

        # relative_velocity += 1e-3 # WARNING !!!!!!!!!!!!!!!
        relative_velocity *= 1.01

        f1_magnitude_vel = -relative_velocity * self.lr[0].mass / dt
        f2_magnitude_vel = relative_velocity * self.lr[1].mass / dt

        # also the other forces in this instance needs to be cleared as well
        net_force1 = self.lr[0].get_net_force()
        net_force2 = self.lr[1].get_net_force()

        net_force_component1 = (
            net_force1[0] * tension_vector[0] + net_force1[1] * tension_vector[1]
        )
        net_force_component2 = (
            net_force2[0] * tension_vector[0] + net_force2[1] * tension_vector[1]
        )

        relative_force_component = net_force_component1 - net_force_component2

        f1_magnitude_force = -relative_force_component
        f2_magnitude_force = relative_force_component

        # adding direction to it
        f1 = [
            tension_vector[0] * (f1_magnitude_vel + f1_magnitude_force),
            tension_vector[1] * (f1_magnitude_vel + f1_magnitude_force),
        ]
        f2 = [
            tension_vector[0] * (f2_magnitude_vel + f2_magnitude_force),
            tension_vector[1] * (f2_magnitude_vel + f2_magnitude_force),
        ]

        # force may not push away from eachother
        projected1 = f1[0] * tension_vector[0] + f1[1] * tension_vector[1]
        if projected1 >= 0:
            f1 = [0, 0]
        projected2 = f2[0] * tension_vector[0] + f2[1] * tension_vector[1]
        if projected2 <= 0:
            f2 = [0, 0]

        # f1 = [f1[0] * extended ** 0.5, f1[1] * extended ** 0.5]
        # f2 = [f2[0] * extended ** 0.5, f2[1] * extended ** 0.5]

        self.lr[0].load_force("tension", f1)
        self.lr[1].load_force("tension", f2)


class Spring:
    lr: list[Entity | Static_entity]
    balance_point: float
    spring_const: float
    amplitude: float
    frequency: float

    def __init__(
        self,
        l: Entity | Static_entity,
        r: Entity | Static_entity,
        balance_point: float,
        spring_const: float = 10,
        amplitude: float = 5,
        frequency: float = 10,
    ):
        self.lr = [l, r]
        self.balance_point = balance_point
        self.spring_const = spring_const
        self.amplitude = amplitude
        self.frequency = frequency

    def apply_spring_force(self, dt):
        xy1 = self.lr[0].shape.centroid.coords[0]
        xy2 = self.lr[1].shape.centroid.coords[0]
        dist = vector2magnitude(xy1, xy2)
        k = dist - self.balance_point

        # 1 to 2
        tension_force_vector = [(xy1[0] - xy2[0]) / dist, (xy1[1] - xy2[1]) / dist]

        f1_magnitude = -k * self.spring_const
        f2_magnitude = k * self.spring_const

        f1 = [
            f1_magnitude * tension_force_vector[0],
            f1_magnitude * tension_force_vector[1],
        ]
        f2 = [
            f2_magnitude * tension_force_vector[0],
            f2_magnitude * tension_force_vector[1],
        ]

        self.lr[0].load_force("spring", f1)
        self.lr[1].load_force("spring", f2)


class World:
    entities: list[Entity]
    screen: pygame.SurfaceType
    springs: list[Spring]
    ropes: list[Rope]
    G: list[float]

    def __init__(self, screen_size: Sequence[int], make_scr=True):
        self.entities = []
        self.springs = []
        self.ropes = []
        self.G = [0, 98]
        if make_scr:
            self.screen = pygame.display.set_mode(screen_size)

    def tick(self, dt: float, force_scale: float) -> None:
        self.interactions(dt)

    def clear_force_caches(self):
        for entity in self.entities:
            entity.clear_force_cache()

    def add_entity(self, entity: Entity):
        self.entities.append(entity)

    def add_spring(self, spring: Spring):
        self.springs.append(spring)

    def add_rope(self, rope: Rope):
        self.ropes.append(rope)

    def interactions(self, dt: float):
        for entity in self.entities:
            entity.load_force("gravity", [0, self.G[1] * entity.mass])
        for spring in self.springs:
            spring.apply_spring_force(dt)
        for rope in self.ropes:
            rope.apply_tension_force(dt)
        # shi shan code that might make stuff work
        MAX_ITERATIONS = 114
        for iteration in range(MAX_ITERATIONS):  # temporary
            # self.entities = deepcopy(self.entities)
            no_modification = True
            for i in range(len(self.entities)):
                for j in range(i + 1, len(self.entities)):
                    if self.entities[i].shape.intersects(self.entities[j].shape):
                        # Normal force calculations automatically handle rotations
                        no_modification &= self.apply_normal_force(
                            self.entities[i], self.entities[j], dt, iteration == 0
                        )
            if no_modification:
                break
        else:
            print("exceeded max iterations")
        # friction
        for i in range(len(self.entities)):
            for j in range(i + 1, len(self.entities)):
                if self.entities[i].shape.intersects(self.entities[j].shape):
                    self.apply_friction(self.entities[i], self.entities[j], dt)
        for entity in self.entities:
            entity.express_forces(dt)
            entity.move(dt)

    def apply_friction(self, entity1: Entity, entity2: Entity, dt: float):
        intersection = entity1.shape.intersection(entity2.shape)
        if intersection.is_empty:
            return

        normal_vector = self.collision_vec(entity1.shape, entity2.shape, intersection)
        if normal_vector == (0, 0):
            return

        tangent_vector = (-normal_vector[1], normal_vector[0])

        relative_velocity = (
            entity1.velocity[0] - entity2.velocity[0]
        ) * tangent_vector[0] + (
            entity1.velocity[1] - entity2.velocity[1]
        ) * tangent_vector[
            1
        ]

        relative_force = (
            entity1.get_net_force()[0] - entity2.get_net_force()[0]
        ) * tangent_vector[0] + (
            entity1.get_net_force()[1] - entity2.get_net_force()[1]
        ) * tangent_vector[
            1
        ]

        net_fn_noV_1 = add_vecs(entity1.force_cache["*fn_noV"])
        net_fn_1 = add_vecs(entity1.force_cache["normal_force"])
        if linalg.norm(net_fn_noV_1) < linalg.norm(net_fn_1):
            t = "*fn_noV"
        else:
            t = "normal_force"

        normal_force_magnitude = abs(
            add_vecs(entity1.force_cache[t])[0] * normal_vector[0]
            + add_vecs(entity1.force_cache[t])[1] * normal_vector[1]
        ) + abs(
            add_vecs(entity2.force_cache[t])[0] * normal_vector[0]
            + add_vecs(entity2.force_cache[t])[1] * normal_vector[1]
        )

        mu1s = entity1.static_friction_coefficient
        mu2s = entity2.static_friction_coefficient
        mu_effs = (mu1s * mu2s) ** 0.5

        mu1k = entity1.kinetic_friction_coefficient
        mu2k = entity2.kinetic_friction_coefficient
        mu_effk = (mu1k * mu2k) ** 0.5

        relative_velocity_dir = 1 if relative_velocity > 0 else -1
        relative_force_dir = 1 if relative_force > 0 else -1

        # static / kinetic
        # static
        if abs(relative_velocity) < 1:
            friction_force_magnitude_vel1 = (
                min(
                    mu_effs * normal_force_magnitude,  # max static friction
                    abs(relative_velocity) / dt * entity1.mass,
                )
                * relative_velocity_dir
            )
            friction_force_magnitude_vel2 = (
                min(
                    mu_effs * normal_force_magnitude,  # max static friction
                    abs(relative_velocity) / dt * entity2.mass,
                )
                * relative_velocity_dir
            )

            remaining1 = (
                mu_effs * normal_force_magnitude - friction_force_magnitude_vel1
            )
            remaining2 = (
                mu_effs * normal_force_magnitude - friction_force_magnitude_vel2
            )

            friction_force_magnitude_force1 = (
                min(
                    remaining1,
                    abs(relative_force),
                )
                * relative_force_dir
            )
            friction_force_magnitude_force2 = (
                min(
                    remaining2,
                    abs(relative_force),
                )
                * relative_force_dir
            )
            # input()
        else:
            # kinetic
            # an issue with this is that initially impacting objects have a high FN for 1 dt (canceling velocity)
            # we don't want that when calculating friction

            friction_force_magnitude_vel1 = (
                min(
                    mu_effk * normal_force_magnitude,  # max kinetic friction
                    abs(relative_velocity) / dt * entity1.mass,
                )
                * relative_velocity_dir
            )
            friction_force_magnitude_vel2 = (
                min(
                    mu_effk * normal_force_magnitude,  # max kinetic friction
                    abs(relative_velocity) / dt * entity2.mass,
                )
                * relative_velocity_dir
            )

            friction_force_magnitude_force1 = 0
            friction_force_magnitude_force2 = 0

            # friction_force_magnitude_vel = (
            #     mu_eff * normal_force_magnitude * relative_velocity_dir
            # )
            # friction_force_magnitude_force = 0

        friction_force1 = [
            -(friction_force_magnitude_vel1 + friction_force_magnitude_force1)
            * tangent_vector[0],
            -(friction_force_magnitude_vel1 + friction_force_magnitude_force1)
            * tangent_vector[1],
        ]

        friction_force2 = [
            -(friction_force_magnitude_vel2 + friction_force_magnitude_force2)
            * tangent_vector[0],
            -(friction_force_magnitude_vel2 + friction_force_magnitude_force2)
            * tangent_vector[1],
        ]

        entity1.load_force("friction", friction_force1)
        entity2.load_force("friction", [-friction_force2[0], -friction_force2[1]])

    def calc_normal_force(
        self, entity1: Entity, entity2: Entity, dt: float, account_for_vel: bool
    ):
        """
        account_for_vel = true only in the first iteration
        """
        factor = 1

        intersection = entity1.shape.intersection(entity2.shape)
        if intersection.is_empty:
            return

        # a normalized vector perpendicular to the "line" of collision
        # the collision is most likely not a line due to delta time
        normal_vector = self.collision_vec(entity1.shape, entity2.shape, intersection)

        if normal_vector is None:
            return [[0.0, 0.0] for _ in range(4)]

        # ensure the normal vector always points from entity2 to entity1
        if (
            normal_vector[0] * (entity1.shape.centroid.x - entity2.shape.centroid.x)
            + normal_vector[1] * (entity1.shape.centroid.y - entity2.shape.centroid.y)
        ) < 0:
            normal_vector = (-normal_vector[0], -normal_vector[1])

        # dot product between the vector and the velocities
        # this results in a velocity component along the perpendicular vector
        if account_for_vel:
            velocity_component1 = (
                entity1.velocity[0] * normal_vector[0]
                + entity1.velocity[1] * normal_vector[1]
            )
            velocity_component2 = (
                entity2.velocity[0] * normal_vector[0]
                + entity2.velocity[1] * normal_vector[1]
            )
        else:
            velocity_component1 = 0.0
            velocity_component2 = 0.0

        relative_velocity_component = velocity_component1 - velocity_component2

        # calculate the magnitue of the force need to stop this relative motion
        # you need to decelerate it within in dt, therefore / dt
        f1_magnitude_vel = max(0, -relative_velocity_component * entity1.mass / dt)
        f2_magnitude_vel = min(0, relative_velocity_component * entity2.mass / dt)

        # also the other forces in this instance needs to be cleared as well
        net_force1 = entity1.get_net_force()
        net_force2 = entity2.get_net_force()

        net_force_component1 = (
            net_force1[0] * normal_vector[0] + net_force1[1] * normal_vector[1]
        )
        net_force_component2 = (
            net_force2[0] * normal_vector[0] + net_force2[1] * normal_vector[1]
        )

        relative_force_component = net_force_component1 - net_force_component2

        f1_magnitude_force = max(0, -relative_force_component)
        f2_magnitude_force = min(0, relative_force_component)

        # adding direction to it

        scale = 1

        f1 = [
            normal_vector[0] * (f1_magnitude_vel + f1_magnitude_force) * scale * factor,
            normal_vector[1] * (f1_magnitude_vel + f1_magnitude_force) * scale * factor,
        ]
        f2 = [
            normal_vector[0] * (f2_magnitude_vel + f2_magnitude_force) * scale * factor,
            normal_vector[1] * (f2_magnitude_vel + f2_magnitude_force) * scale * factor,
        ]

        f1_noV = [
            normal_vector[0] * f1_magnitude_force * scale * factor,
            normal_vector[1] * f1_magnitude_force * scale * factor,
        ]
        f2_noV = [
            normal_vector[0] * f2_magnitude_force * scale * factor,
            normal_vector[1] * f2_magnitude_force * scale * factor,
        ]
        return [f1, f2, f1_noV, f2_noV]

    def apply_normal_force(
        self, entity1: Entity, entity2: Entity, dt: float, account_for_vel: bool
    ) -> bool:
        # if both are static
        if isinstance(entity1, Static_entity) and isinstance(entity2, Static_entity):
            return True

        # static-dynamic
        elif isinstance(entity1, Static_entity) and not isinstance(
            entity2, Static_entity
        ):
            # entity2 is dynamic, entity1 is static
            return self._apply_normal_force_static_dynamic(
                entity2, entity1, dt, account_for_vel
            )
        elif isinstance(entity2, Static_entity) and not isinstance(
            entity1, Static_entity
        ):
            # entity1 is dynamic, entity2 is static
            return self._apply_normal_force_static_dynamic(
                entity1, entity2, dt, account_for_vel
            )

        res = self.calc_normal_force(entity1, entity2, dt, account_for_vel)
        if res is None:
            return True
        elif linalg.norm(res[0]) < 1e-10 and linalg.norm(res[1]) < 1e-10:
            return True
        f1, f2, f1_noV, f2_noV = res

        # applying it
        entity1.load_force("normal_force", f1)
        entity2.load_force("normal_force", f2)

        entity1.load_force("*fn_noV", f1_noV)
        entity2.load_force("*fn_noV", f2_noV)

        return False

    def _apply_normal_force_static_dynamic(
        self, dynamic: Entity, static: Static_entity, dt: float, account_for_vel: bool
    ) -> bool:
        """Optimized normal force for static-dynamic pairs"""
        # Simplified calculation for static-dynamic collisions
        intersection = dynamic.shape.intersection(static.shape)
        if intersection.is_empty:
            return True

        normal_vector = self.collision_vec(dynamic.shape, static.shape, intersection)
        if normal_vector == (0, 0):
            return True

        # Ensure the normal vector points from static to dynamic
        if (
            normal_vector[0] * (dynamic.shape.centroid.x - static.shape.centroid.x)
            + normal_vector[1] * (dynamic.shape.centroid.y - static.shape.centroid.y)
        ) < 0:
            normal_vector = (-normal_vector[0], -normal_vector[1])

        # Velocity component (only dynamic body has velocity)
        if account_for_vel:
            velocity_component = (
                dynamic.velocity[0] * normal_vector[0]
                + dynamic.velocity[1] * normal_vector[1]
            )
        else:
            velocity_component = 0.0

        # Force needed to stop motion toward static body
        f_magnitude_vel = max(0, -velocity_component * dynamic.mass / dt)

        # Other forces in the system
        net_force = dynamic.get_net_force()
        net_force_component = (
            net_force[0] * normal_vector[0] + net_force[1] * normal_vector[1]
        )

        f_magnitude_force = max(0, -net_force_component)

        # Combine forces
        scale = 1
        factor = 1
        f = [
            normal_vector[0] * (f_magnitude_vel + f_magnitude_force) * scale * factor,
            normal_vector[1] * (f_magnitude_vel + f_magnitude_force) * scale * factor,
        ]
        f_no_v = [
            normal_vector[0] * f_magnitude_force * scale * factor,
            normal_vector[1] * f_magnitude_force * scale * factor,
        ]

        if linalg.norm(f) < 1e-10 and linalg.norm(f_no_v) < 1e-10:
            return True

        # Only apply force to dynamic body (static body ignores forces)
        dynamic.load_force("normal_force", f)
        dynamic.load_force("*fn_noV", f_no_v)

        return False

    def collision_vec(self, shape1: Polygon, shape2: Polygon, intersection):
        if isinstance(intersection, Point):
            # centroid to centroid
            dir = (
                shape1.centroid.x - intersection.x,
                shape1.centroid.y - intersection.y,
            )
            length = (dir[0] ** 2 + dir[1] ** 2) ** 0.5
            dir_normalized = (dir[0] / length, dir[1] / length)
            return dir_normalized
        elif isinstance(intersection, LineString):
            # perpendicular to collision line
            coords = list(intersection.coords)
            if len(coords) >= 2:
                # parallel
                dx = coords[1][0] - coords[0][0]
                dy = coords[1][1] - coords[0][1]
                # perpendicular
                normal_vector = (-dy, dx)
                # normalize
                length = (normal_vector[0] ** 2 + normal_vector[1] ** 2) ** 0.5
                if length == 0:
                    return (0.0, 0.0)
                dir_normalized: tuple[float, float] = (
                    normal_vector[0] / length,
                    normal_vector[1] / length,
                )
                return dir_normalized
        elif isinstance(intersection, (Polygon, MultiPolygon)):
            # Project both shapes onto the normal
            def project(shape, normal):
                coords = list(shape.exterior.coords)
                min_proj = float("inf")
                max_proj = -float("inf")
                for coord in coords:
                    proj = coord[0] * normal[0] + coord[1] * normal[1]
                    if proj < min_proj:
                        min_proj = proj
                    if proj > max_proj:
                        max_proj = proj
                return min_proj, max_proj

            # MTV

            # Calculate the collision normal based on the edges of the intersecting polygons
            # Find the minimum translation vector (MTV) to resolve the collision
            # Get the edges of shape1 and shape2
            def get_edges(
                shape,
            ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
                coords = list(shape.exterior.coords)
                edges: list[tuple[tuple[float, float], tuple[float, float]]] = [None] * (len(coords) - 1)  # type: ignore
                for i in range(len(coords) - 1):
                    edge = (coords[i], coords[i + 1])
                    edges[i] = edge
                return edges

            edges1 = get_edges(shape1)
            edges2 = get_edges(shape2)

            # Find the edge with the smallest overlap (minimum translation vector)
            min_overlap = float("inf")
            normal_vector: tuple[float, float] = (0, 0)

            # Check edges of shape1
            for edge in edges1:
                # Calculate the edge direction
                dx = edge[1][0] - edge[0][0]
                dy = edge[1][1] - edge[0][1]
                # Calculate the normal vector (perpendicular to the edge)
                normal = (-dy, dx)
                # Normalize the normal vector
                length = (normal[0] ** 2 + normal[1] ** 2) ** 0.5
                if length == 0:
                    continue
                normal = (normal[0] / length, normal[1] / length)

                min1, max1 = project(shape1, normal)
                min2, max2 = project(shape2, normal)

                # Calculate overlap
                overlap = min(max1, max2) - max(min1, min2)
                if overlap < min_overlap:
                    min_overlap = overlap
                    normal_vector = normal

            # Check edges of shape2
            for edge in edges2:
                # Calculate the edge direction
                dx = edge[1][0] - edge[0][0]
                dy = edge[1][1] - edge[0][1]
                # Calculate the normal vector (perpendicular to the edge)
                normal: tuple[float, float] = (-dy, dx)
                # Normalize the normal vector
                length = (normal[0] ** 2 + normal[1] ** 2) ** 0.5
                if length == 0:
                    continue
                normal = (normal[0] / length, normal[1] / length)

                # Project both shapes onto the normal
                min1, max1 = project(shape1, normal)
                min2, max2 = project(shape2, normal)

                # Calculate overlap
                overlap = min(max1, max2) - max(min1, min2)
                if overlap < min_overlap:
                    min_overlap = overlap
                    normal_vector = normal

            return normal_vector
        return (0.0, 0.0)


class God:
    world: World
    prev_run_time: float
    pov_displacement: list[float]
    scale: float
    force_scale: float
    forceType2Color: dict[str, Sequence[int]]

    def __init__(self, world: World):
        self.world = world
        self.pov_displacement = [0, 0]
        self.scale = 1
        self.force_scale = 0.01
        self.prev_run_time = 0

        self.forceType2Color = {
            "gravity": [255, 0, 0],
            "normal_force": [0, 255, 0],
            "friction": [0, 0, 255],
            "spring": [255, 0, 255],
            "tension": [255, 255, 0],
        }

    def tick_supervised(self, tps: float, force_scale: float):
        dt = 1 / tps
        t0 = time()
        time_diff = dt - self.prev_run_time
        if time_diff >= 0:
            sleep(time_diff)
        else:
            # dt += time_diff
            pass
        if dt != 0:
            self.world.tick(dt, force_scale)
        self.show(self.world.screen)
        self.world.clear_force_caches()
        self.prev_run_time = time() - t0

    def translate_pov(self, xy: Sequence[float]):
        self.pov_displacement[0] += xy[0]
        self.pov_displacement[1] += xy[1]

    def change_scale(self, ds: float):
        self.scale += ds
        self.scale = max(0.1, self.scale)

    def show(self, screen: pygame.SurfaceType):
        screen.fill((0, 0, 0))
        # drawing the entities them selves
        shapes: list[tuple[Polygon, Entity]] = [
            (entity.shape, entity) for entity in self.world.entities
        ]
        for entity in self.world.entities:
            xArray, yArray = entity.shape.exterior.xy
            points = list(zip(xArray, yArray))
            points = [self.true_pos2screen_pos(point) for point in points]
            pygame.draw.polygon(screen, (255, 255, 255), points)
        # ropes
        for rope in self.world.ropes:
            p1 = self.true_pos2screen_pos(rope.lr[0].shape.centroid.coords[0])
            p2 = self.true_pos2screen_pos(rope.lr[1].shape.centroid.coords[0])
            points = rope_curve(p1, p2, rope.length / self.scale)
            pygame.draw.lines(screen, (130, 130, 130), False, points=points)
        # springs
        for spring in self.world.springs:
            p1 = self.true_pos2screen_pos(spring.lr[0].shape.centroid.coords[0])
            p2 = self.true_pos2screen_pos(spring.lr[1].shape.centroid.coords[0])
            points = spring_wave(
                p1,
                p2,
                spring.balance_point,
                amplitude=spring.amplitude,
                frequency=spring.frequency,
            )
            pygame.draw.lines(screen, (130, 130, 130), False, points=points)
        # mass labeling
        for shape, entity in shapes:
            if isinstance(entity, Static_entity):
                continue
            xy = shape.centroid.coords[0]
            xy = self.true_pos2screen_pos(xy)
            txt = FONTS[int(13 * self.scale)].render(
                f"{entity.mass}kg", True, (0, 0, 0)
            )
            rect = txt.get_rect()
            rect.center = xy  # pyright: ignore
            screen.blit(txt, rect)
        # forde labeling
        for shape, entity in shapes:
            xy = shape.centroid.coords[0]
            xy = self.true_pos2screen_pos(xy)
            for t, vecs in entity.force_cache.items():
                if t[0] == "*":
                    continue
                color = self.forceType2Color[t]
                for vec in vecs:
                    vec = [
                        vec[0] * self.force_scale * (1 / self.scale),
                        vec[1] * self.force_scale * (1 / self.scale),
                    ]
                    # vec = [100, 100]  # TEMP
                    # better visual effects in the future perhaps
                    pygame.draw.line(
                        screen, color, xy, [xy[i] + vec[i] for i in range(2)], 1
                    )
        pygame.display.update()

    def true_pos2screen_pos(self, pos) -> list[float]:
        x, y = pos
        x -= self.pov_displacement[0] + self.world.screen.get_size()[0] / 2
        y -= self.pov_displacement[1] + self.world.screen.get_size()[1] / 2
        x *= self.scale
        y *= self.scale
        x += self.world.screen.get_size()[0] / 2
        y += self.world.screen.get_size()[1] / 2
        return [x, y]

    def screen_pos2true_pos(self, screen_pos) -> tuple[float, float]:
        screen_w, screen_h = self.world.screen.get_size()
        x_screen, y_screen = screen_pos

        x = x_screen - screen_w / 2
        y = y_screen - screen_h / 2
        x /= self.scale
        y /= self.scale
        x += self.pov_displacement[0] + screen_w / 2
        y += self.pov_displacement[1] + screen_h / 2

        return (x, y)


if __name__ == "__main__":
    screen_size = (500, 750)
    w = World(screen_size)
    god = God(w)
    """
    w.add_entity(
        Entity(
            shape=translate(
                rotate(
                    Polygon(
                        ([50, 50 + 35], [100, 50 + 35], [100, 100 + 35], [50, 100 + 35])
                    ),
                    -45,
                ),
                200,
            ),
            mass=100,
            static_friction_coefficient=0.5,
            kinetic_friction_coefficient=0.2,
        )
    )
    w.add_entity(
        Entity(
            shape=translate(
                rotate(
                    Polygon(
                        ([50, 50 + 35], [100, 50 + 35], [100, 100 + 35], [50, 100 + 35])
                    ),
                    -45,
                ),
                270,
                -60,
            ),
            mass=100,
            static_friction_coefficient=0.5,
            kinetic_friction_coefficient=0.2,
        )
    )
    w.add_entity(
        Static_entity(
            shape=translate(
                rotate(
                    Polygon(
                        (
                            [0, 50 + 35 + 300],
                            [400, 50 + 35 + 300],
                            [400, 100 + 35 + 300],
                            [0, 100 + 35 + 300],
                        ),
                    ),
                    -45,
                ),
                100,
                -200,
            ),
            mass=100,
            static_friction_coefficient=0.6,
            kinetic_friction_coefficient=0.4,
        )
    )
    w.add_entity(
        Static_entity(
            shape=Polygon(
                (
                    [100, 100],
                    [110, 100],
                    [110, 110],
                    [100, 110],
                )
            ),
            mass=100,
            static_friction_coefficient=0.5,
            kinetic_friction_coefficient=0.4,
        )
    )
    w.add_entity(
        Entity(
            shape=translate(
                rotate(
                    Polygon(
                        ([50, 50 + 35], [100, 50 + 35], [100, 100 + 35], [50, 100 + 35])
                    ),
                    -45,
                ),
                -50,
                50,
            ),
            mass=100,
            static_friction_coefficient=0.5,
            kinetic_friction_coefficient=0.2,
        )
    )
    w.add_entity(
        Entity(
            shape=translate(
                rotate(
                    Polygon(
                        ([50, 50 + 35], [100, 50 + 35], [100, 100 + 35], [50, 100 + 35])
                    ),
                    -45,
                ),
                300,
                -70,
            ),
            mass=100,
            static_friction_coefficient=0.5,
            kinetic_friction_coefficient=0.2,
        )
    )
    w.add_rope(Rope(w.entities[0], w.entities[1], 200))
    w.add_rope(Rope(w.entities[2], w.entities[4], 300))
    w.add_spring(Spring(w.entities[0], w.entities[4], 100, 3))
    w.add_spring(Spring(w.entities[1], w.entities[3], 100, 20))
    w.entities[0].velocity = [-10, 0]
    """

    # god.translate_pov((0, -50))
    tps = 100
    pressed = set()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                pressed.add(event.key)
            elif event.type == pygame.KEYUP:
                pressed.remove(event.key)

        god.tick_supervised(tps, 0.1)
        # god.change_scale((screen_size[0] / 2, screen_size[1] / 2), 0.001)
        # sleep(1 / tps)
