# VISUAL MIDDLE-SCHOOL PHYSICS

import sys

import pygame

import engine
from engine import (
    Entity,
    God,
    Polygon,
    Rope,
    Spring,
    Static_entity,
    World,
    rotate,
    translate,
)

pygame.init()


class Interface:
    world: World
    god: God
    pressed: set

    def __init__(self, screen_size):
        self.world = World(screen_size)
        self.god = God(self.world)
        self.pressed = set()

        self.world.add_entity(
            Entity(
                shape=translate(
                    rotate(
                        Polygon(
                            (
                                [50, 50 + 35],
                                [100, 50 + 35],
                                [100, 100 + 35],
                                [50, 100 + 35],
                            )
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
        self.world.add_entity(
            Entity(
                shape=translate(
                    rotate(
                        Polygon(
                            (
                                [50, 50 + 35],
                                [100, 50 + 35],
                                [100, 100 + 35],
                                [50, 100 + 35],
                            )
                        ),
                        -45,
                    ),
                    270,
                    -60,
                ),
                mass=100,
                static_friction_coefficient=8,
                kinetic_friction_coefficient=7,
            )
        )
        self.world.add_entity(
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
        self.world.add_entity(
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
        self.world.add_entity(
            Entity(
                shape=translate(
                    rotate(
                        Polygon(
                            (
                                [50, 50 + 35],
                                [100, 50 + 35],
                                [100, 100 + 35],
                                [50, 100 + 35],
                            )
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
        self.world.add_entity(
            Entity(
                shape=translate(
                    rotate(
                        Polygon(
                            (
                                [50, 50 + 35],
                                [100, 50 + 35],
                                [100, 100 + 35],
                                [50, 100 + 35],
                            )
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
        self.world.add_rope(Rope(self.world.entities[0], self.world.entities[1], 200))
        self.world.add_rope(Rope(self.world.entities[2], self.world.entities[4], 300))
        self.world.add_spring(
            Spring(self.world.entities[0], self.world.entities[4], 100, 30)
        )
        self.world.add_spring(
            Spring(self.world.entities[1], self.world.entities[3], 100, 200)
        )
        self.world.entities[0].velocity = [-10, 0]

    def handle_events(self):
        wheel_flag = True
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                self.pressed.add(event.key)
            elif event.type == pygame.KEYUP:
                self.pressed.remove(event.key)
            elif event.type == pygame.MOUSEWHEEL:
                if event.y > 0:
                    self.pressed.add(pygame.BUTTON_WHEELUP)
                    if pygame.BUTTON_WHEELDOWN in self.pressed:
                        self.pressed.remove(pygame.BUTTON_WHEELDOWN)
                elif event.y < 0:
                    self.pressed.add(pygame.BUTTON_WHEELDOWN)
                    if pygame.BUTTON_WHEELUP in self.pressed:
                        self.pressed.remove(pygame.BUTTON_WHEELUP)
                wheel_flag = False
            elif event.type == pygame.MOUSEMOTION:
                if pygame.mouse.get_pressed()[0]:
                    self.god.translate_pov([-event.rel[0], -event.rel[1]])
        if wheel_flag:
            if pygame.BUTTON_WHEELDOWN in self.pressed:
                self.pressed.remove(pygame.BUTTON_WHEELDOWN)
            if pygame.BUTTON_WHEELUP in self.pressed:
                self.pressed.remove(pygame.BUTTON_WHEELUP)

        if pygame.K_w in self.pressed:
            self.god.translate_pov((0 / self.god.scale, -1 / self.god.scale))
        if pygame.K_s in self.pressed:
            self.god.translate_pov((0 / self.god.scale, 1 / self.god.scale))
        if pygame.K_a in self.pressed:
            self.god.translate_pov((-1 / self.god.scale, 0 / self.god.scale))
        if pygame.K_d in self.pressed:
            self.god.translate_pov((1 / self.god.scale, 0 / self.god.scale))
        if pygame.BUTTON_WHEELUP in self.pressed:
            self.god.change_scale(0.05)
        if pygame.BUTTON_WHEELDOWN in self.pressed:
            self.god.change_scale(-0.05)

    def run(self):
        while True:
            self.handle_events()
            self.god.tick_supervised(100, 0.1)


if __name__ == "__main__":
    screen_size = (750, 750)
    interface = Interface(screen_size)
    interface.run()
