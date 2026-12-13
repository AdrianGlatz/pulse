import pygame
from pathlib import Path


WINDOW_SIZE = 800
SPRITE_DIR = Path(__file__).resolve().parent.parent / "assets" / "sprites"
SPRITE_NAMES = ["rabbit_standard", "rabbit_sleeping", "wolf", "food_gras", "ground"]


def draw_simulation(simulation, screen, sprites, cell_size):
    world = simulation.world

    for y in range(world.height):
        for x in range(world.width):
            screen.blit(
                sprites["ground"],
                (x * cell_size, y * cell_size)
            )

    for food in simulation.world.foods:
        screen.blit(
            sprites["food_gras"],
            (food[0] * cell_size, food[1] * cell_size)
        )

    for predator in simulation.predators:
        screen.blit(
            sprites["wolf"],
            (predator.x * cell_size, predator.y * cell_size)
        )

    for organism in simulation.organisms:
        if not organism.alive:
            continue

        if not organism.sleeping:
            screen.blit(
                sprites["rabbit_standard"],
                (organism.x * cell_size, organism.y * cell_size)
            )
        else:
            screen.blit(
                sprites["rabbit_sleeping"],
                (organism.x * cell_size, organism.y * cell_size)
            )



def visualize_world(simulation):
    cell_size = WINDOW_SIZE // max(simulation.world.width, simulation.world.height)

    pygame.init()
    screen = pygame.display.set_mode(
        (simulation.world.width * cell_size, simulation.world.height * cell_size)
    )
    pygame.display.set_caption("Organism Simulation")

    sprites = load_sprites(cell_size)
    running = True
    clock = pygame.time.Clock()
    elapsed = 0
    interval = 1 / 6

    while running:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        screen.fill((255, 255, 255))
        draw_simulation(simulation, screen, sprites, cell_size)
        pygame.display.flip()
        dt = clock.tick(60) / 1000.0
        elapsed += dt
        if elapsed >= interval:

            simulation.step(training=False)

            elapsed -= interval

    pygame.quit()

def load_sprites(cell_size):
    sprites = {}

    for name in SPRITE_NAMES:
        sprites[name] = pygame.image.load(SPRITE_DIR / f"{name}.png").convert_alpha()
        sprites[name] = pygame.transform.scale(sprites[name], (cell_size, cell_size))

    return sprites
