import pygame
import math
import sys
import random
import os

# 初始化 
pygame.init()

# --- 配置 ---
WIDTH, HEIGHT = 500, 500
SCREEN_SIZE = (WIDTH, HEIGHT)
FPS = 60

# --- 颜色调色板 (SPalettes) ---
class SPalettes:
    def __init__(self):
        self.white = (255, 255, 255)
        self.lightgrey = (200, 200, 200)
        self.grey = (130, 130, 130)
        self.darkgrey = (46, 46, 46)
        self.black = (0, 0, 0)
        self.gold = (255, 215, 0)
        
        # Cherry Soda Palette Matches exact values from spalette.pde
        self.cherrysoda = [
            (32, 16, 0),     # 0: bg
            (57, 17, 7),     # 1
            (125, 12, 30),   # 2: attract
            (162, 30, 67),   # 3
            (255, 242, 225)  # 4: particle
        ]
        
        # Cyber Crime Palette Matches exact values from spalette.pde
        self.cybercrime = [
            (142, 252, 213), # 0: repel field
            (108, 190, 228), # 1
            (76, 128, 237),  # 2: repel
            (39, 59, 242),   # 3
            (10, 0, 254)     # 4
        ]

sp = SPalettes()
myPalette = sp.cherrysoda
myPalette2 = sp.cybercrime

# --- 全局状态 ---
screen = pygame.display.set_mode(SCREEN_SIZE)
pygame.display.set_caption("Particle Field - Pygame Edition")
clock = pygame.time.Clock()

particles = []
spring_pairs = []
attractors = []
attractor_mode = "Attract" # Modes: "Attract", "Repel", "Particle", "Blackhole", "Spring", "Dynamic"
grabbed_attractor = None
is_mouse_pressed = False

# Font for loading screen
font_bold = pygame.font.SysFont("Arial", 20, bold=True)


# --- 类定义 ---

class Particle:
    def __init__(self, x, y, vel_x, vel_y):
        self.x = x
        self.y = y
        self.vel_x = vel_x
        self.vel_y = vel_y
        self.active = True
        
    def move(self):
        if not self.active: return
        
        self.x += self.vel_x
        self.y += self.vel_y
        
        for attractor in attractors:
            # dist check
            d = math.hypot(self.x - attractor.x, self.y - attractor.y)
            
            if attractor.mode == "Drag":
                if d < attractor.attraction_radius:
                    # Apply drag force proportional to current velocity
                    # vel = vel - (k * vel) => vel *= (1 - k)
                    self.vel_x *= 0.96
                    self.vel_y *= 0.96
                continue # Skip push/pull logic

            # logic: attractionMultiplier = (mode == Attract or Blackhole) ? 1 : -1
            mult = 1 if attractor.mode in ["Attract", "Blackhole"] else -1
            
            if d < attractor.attraction_radius:
                # Processing: velX += ((thisAttractor.x - x) * attractionMultiplier) / 500;
                self.vel_x += ((attractor.x - self.x) * mult) / 500
                self.vel_y += ((attractor.y - self.y) * mult) / 500
            
            if attractor.mode == "Blackhole":
                if d < 10:
                    self.active = False
                    
        # Boundary checks (Bounce)
        if self.x > WIDTH or self.x < 0:
            self.vel_x *= -1
            self.x += self.vel_x * 2
        
        if self.y > HEIGHT or self.y < 0:
            self.vel_y *= -1
            self.y += self.vel_y * 2
            
    def render(self, surface):
        if not self.active: return
        # noStroke, fill(myPalette[4])
        # ellipse(x, y, 5, 5) -> radius 2.5
        pygame.draw.circle(surface, myPalette[4], (int(self.x), int(self.y)), 3) # approximate 5px diameter

class SpringPair:
    def __init__(self, x, y):
        self.p1 = Particle(x - 5, y - 5, random.uniform(-1, 1), random.uniform(-1, 1))
        self.p2 = Particle(x + 5, y + 5, random.uniform(-1, 1), random.uniform(-1, 1))
        self.rest_length = 30
        self.k = 0.05
        
    def update(self):
        if not self.p1.active or not self.p2.active:
            return False # Dead

        # Spring Force
        dx = self.p2.x - self.p1.x
        dy = self.p2.y - self.p1.y
        dist = math.hypot(dx, dy)
        if dist == 0: dist = 0.001
        
        force = (dist - self.rest_length) * self.k
        fx = (dx / dist) * force
        fy = (dy / dist) * force
        
        # Apply to velocities
        self.p1.vel_x += fx
        self.p1.vel_y += fy
        self.p2.vel_x -= fx
        self.p2.vel_y -= fy
        
        self.p1.move()
        self.p2.move()
        return True

    def render(self, surface):
        if not self.p1.active or not self.p2.active: return
        # Draw connection
        pygame.draw.line(surface, sp.white, (self.p1.x, self.p1.y), (self.p2.x, self.p2.y), 1)
        self.p1.render(surface)
        self.p2.render(surface)

class AttractorField:
    def __init__(self, x, y, mode):
        self.x = x
        self.y = y
        self.mode = mode
        self.life = 150.0
        
        if mode == "Repel":
            self.field_size = 0.0
        elif mode == "Attract":
            self.field_size = 100.0
        elif mode == "Blackhole":
            self.field_size = 200.0
        elif mode == "Dynamic":
            self.field_size = 0.0
        elif mode == "Drag":
            self.field_size = 0.0 # Starts from center? Or maybe full size constant? Let's use ripples from center for consistency
        else:
            self.field_size = 50.0 # fallback
            
    def render(self, surface, x, y, mode):
        # Update position based on parent attractor (though Processing code passed x,y every frame)
        self.x = x
        self.y = y
        
        # Color & Alpha
        # Pygame requires a surface for per-pixel alpha or we calculate color manually
        alpha = int(max(0, min(255, self.life)))
        
        color = (0,0,0)
        if mode == "Attract":
            color = myPalette[4]
        elif mode == "Repel":
            color = myPalette2[0]
        elif mode == "Blackhole":
            color = sp.darkgrey
        elif mode == "Dynamic":
            color = sp.gold
        elif mode == "Drag":
            color = sp.grey
            
        # Draw ring
        # strokeWeight(5)
        # Using a helper to draw transparent circle
        if self.field_size > 0:
            draw_transparent_circle(surface, color, (self.x, self.y), self.field_size, 5, alpha)
        
        # Update logic
        if mode in ["Repel", "Dynamic", "Drag"]:
            self.field_size += 1
        else: # Attract or Blackhole
            self.field_size -= 1
            
        self.life -= 1.5

def draw_transparent_circle(surface, color, center, diameter, width, alpha):
    """Auxiliary function to draw a circle with alpha."""
    if diameter <= 0: return
    radius = diameter / 2
    
    # Create a temporary surface that can handle alpha
    # Make it large enough to hold the circle
    size = int(diameter + width * 2)
    temp_surf = pygame.Surface((size, size), pygame.SRCALPHA)
    
    # Draw the circle onto the temp surface
    # Center of temp surface is (size/2, size/2)
    # color with alpha
    r, g, b = color
    pygame.draw.circle(temp_surf, (r, g, b, alpha), (size//2, size//2), radius, int(width))
    
    # Blit temp surface to main surface at correct position
    surface.blit(temp_surf, (center[0] - size//2, center[1] - size//2))


class Attractor:
    def __init__(self, x, y, mode):
        self.x = x
        self.y = y
        self.mode = mode
        self.attractor_fields = []
        self.attraction_radius = 70.0
        self.field_interval = 80 # Starts high to trigger first one soon? Processing initialized 80 > 50
        self.vel_x = 0
        self.vel_y = 0

    def move(self, all_attractors):
        pass # Fixed attractors don't move
        
    def render(self, surface):
        # Determine strict radius and color based on mode
        color = sp.black
        stroke_color = None
        stroke_w = 0
        
        if self.mode == "Attract":
            self.attraction_radius = 70
            color = myPalette[2]
        elif self.mode == "Repel":
            self.attraction_radius = 70
            color = myPalette2[2]
        elif self.mode == "Blackhole":
            self.attraction_radius += 0.5
            color = sp.black
            stroke_color = sp.darkgrey
            stroke_w = 3
        elif self.mode == "Dynamic":
            self.attraction_radius = 70
            color = sp.gold
        elif self.mode == "Drag":
            self.attraction_radius = 70
            color = sp.grey
        
        # Draw main body
        # ellipse(x, y, 20, 20) => radius 10
        if stroke_color:
            pygame.draw.circle(surface, stroke_color, (int(self.x), int(self.y)), 10 + stroke_w) # stroke simulation
            pygame.draw.circle(surface, color, (int(self.x), int(self.y)), 10)
        else:
            pygame.draw.circle(surface, color, (int(self.x), int(self.y)), 10)
            
        # Fields
        for field in self.attractor_fields[:]:
            if field.life > 0:
                field.render(surface, self.x, self.y, self.mode)
            else:
                self.attractor_fields.remove(field)
                
    def spawn_fields(self):
        self.field_interval += 1
        if self.field_interval > 50:
            self.field_interval = 0
            self.attractor_fields.append(AttractorField(self.x, self.y, self.mode))

class DynamicAttractor(Attractor):
    def __init__(self, x, y):
        # Acts as a Repeller (Positive Charge) that moves
        super().__init__(x, y, "Dynamic") 
        self.vel_x = random.uniform(-1, 1)
        self.vel_y = random.uniform(-1, 1)
        
    def move(self, all_attractors):
        # Physics: React to other attractors
        for other in all_attractors:
            if other is self: continue
            
            dx = other.x - self.x
            dy = other.y - self.y
            dist = math.hypot(dx, dy)
            
            # Interaction logic
            if other.mode in ["Attract", "Blackhole"]:
                # Case 1: Attracted by Negative (Attract, Blackhole) -> Mimic Particle behavior (Linear Force)
                # Particles use a linear spring force which allows orbits and passing through center
                if dist < other.attraction_radius:
                    self.vel_x += (dx) / 500.0
                    self.vel_y += (dy) / 500.0
            
            elif other.mode in ["Repel", "Dynamic"]:
                # Case 2: Repelled by Positive (Repel, Dynamic) -> Inverse Distance (Electrostatic-like)
                if dist < other.attraction_radius + 100:
                    if dist > 5:
                        # Repel force
                        force = -5.0 / dist # Modest repulsion
                        self.vel_x += (dx / dist) * force
                        self.vel_y += (dy / dist) * force
            
            elif other.mode == "Drag":
                # Case 3: Drag Field -> Friction proportional to velocity
                if dist < other.attraction_radius:
                     self.vel_x *= 0.96
                     self.vel_y *= 0.96

        # Movement
        self.x += self.vel_x
        self.y += self.vel_y
        
        # Drag/Friction - Removed to prevent speed loss (Conservation of Momentum)
        # self.vel_x *= 0.99
        # self.vel_y *= 0.99
        
        # Bounds (Bounce)
        if self.x < 0 or self.x > WIDTH:
            self.vel_x *= -1
            self.x = max(0, min(self.x, WIDTH))
        if self.y < 0 or self.y > HEIGHT:
            self.vel_y *= -1
            self.y = max(0, min(self.y, HEIGHT))

    def render(self, surface):
        super().render(surface)
        # Add a gold indicator in center to distinguish
        pygame.draw.circle(surface, sp.gold, (int(self.x), int(self.y)), 4)

# --- 辅助函数 ---

def bg_layer(surface):
    """Draws the rotating background grid."""
    # fill(sp.white, 3) -> alpha 3/255 mostly transparent
    # In processing rects rotate around Translate point.
    
    # Pre-calculate constants
    w = WIDTH
    h = HEIGHT
    step_x = w / 7
    step_y = h / 7
    rect_w = step_x * 0.5
    rect_h = step_y * 0.5
    
    mouse_x, mouse_y = pygame.mouse.get_pos()
     
    # Iterate grid
    # for (int xGrid = 0; xGrid <= width + (width/7); xGrid += width/7)
    # Processing loops include the edge boundary slightly outside
    
    # Construct grid points
    grid_x_points = []
    curr = 0
    while curr <= w + step_x:
        grid_x_points.append(curr)
        curr += step_x
        
    grid_y_points = []
    curr = 0
    while curr <= h + step_y:
        grid_y_points.append(curr)
        curr += step_y
        
    # Optimized BG approach:
    # Since alpha is so low (3), this is a subtle texture.
    # Let's create a single surface for the rect, and rotate/blit it.
    rect_surf = pygame.Surface((int(rect_w), int(rect_h)), pygame.SRCALPHA)
    rect_surf.fill((*sp.white, 3)) # Use exact alpha 3 from Processing code
    
    for gx in grid_x_points:
        for gy in grid_y_points:
            d = math.hypot(mouse_x - gx, mouse_y - gy)
            
            # Processing: rotate(dist / 200). Positive angle is CLOCKWISE in Processing.
            angle_deg = math.degrees(d / 200.0)
            
            # Surface rotation approach
            # We want to rotate around TOP-LEFT corner of the RECT.
            # Processing: translate(gx, gy); rotate(angle); rect(0,0,w,h)
            # This means the pivot is (gx, gy) which corresponds to (0,0) of the rect's local space.
            
            # Rotate the surface
            # Pygame rotates counter-clockwise for positive degrees. So we use -angle_deg.
            rot_surf = pygame.transform.rotate(rect_surf, -angle_deg)
            
            # Calculate blit position
            # We need to map the top-left corner (0,0) of original rect to correct screen pos after rotation.
            # Pivot point in original rect coords: (0,0)
            # Offset from center of original rect: (-w/2, -h/2). 
            # Vector from Center to Pivot: (-w/2, -h/2).
            # Rotated Vector: Vector from Rotated Center to Rotated Pivot.
            # Screen Pivot Pos = gx, gy.
            # Screen Center Pos = (gx, gy) - RotatedVector(Pivot->Center)
            # Wait. Center of original rect is (w/2, h/2).
            # Vector from Pivot(0,0) to Center is V=(w/2, h/2).
            # Rotated V' = rotate(V).
            # New Center = Pivot(gx,gy) + V'.
            # Blit TopLeft = New Center - (rot_w/2, rot_h/2).
            
            rad = d / 200.0
            # V = (w/2, h/2)
            # Rotate V by angle `rad` clockwise
            # x' = x cos(a) - y sin(a)
            # y' = x sin(a) + y cos(a)
            vx, vy = rect_w/2, rect_h/2
            
            rx = vx * math.cos(rad) - vy * math.sin(rad)
            ry = vx * math.sin(rad) + vy * math.cos(rad)
            
            new_center_x = gx + rx
            new_center_y = gy + ry
            
            rot_rect = rot_surf.get_rect(center=(new_center_x, new_center_y))
            surface.blit(rot_surf, rot_rect)


def draw_ui(surface):
    # dist checks hardcoded from processing
    # UI positions: 
    # Attract: (30, h-30)
    # Repel: (70, h-30)
    # Particle: (110, h-30)
    # Clear Attr: (150, h-30)
    # Clear Part: (190, h-30)
    # Blackhole: (30, h-70)
    # Spring: (110, h-70) # New Button (was 70, h-70 in prev thought, actually positioned at 70,h-70 in code? Let's check code)
    # wait, Spring code used (70, h-70). Wait, Repel is at (70, h-30). Blackhole is at (30, h-70).
    # Previous Spring edit: draw_ui_circle(surface, myPalette2[1], (70, h-70), 30, filled=True)
    # So Spring is at (70, h-70).
    # New Dynamic Button: (110, h-70).
    
    h = HEIGHT
    
    # Buttons
    # Attract
    draw_ui_circle(surface, myPalette[2], (30, h-30), 30, filled=True)
    # Repel
    draw_ui_circle(surface, myPalette2[2], (70, h-30), 30, filled=True)
    # Particle
    draw_ui_circle(surface, myPalette[4], (110, h-30), 30, filled=True)
    
    # Clear Attractors (Circle)
    # stroke(myPalette[4], 255); strokeWeight(3); noFill()
    pygame.draw.circle(surface, myPalette[4], (150, h-30), 15, 3)
    
    # Clear Particles (Small Circle)
    # strokeWeight(4)
    pygame.draw.circle(surface, myPalette[4], (190, h-30), 7, 3) # radius 7.5 -> 7
    
    # Blackhole
    # stroke(sp.darkgrey); strokeWeight(3); fill(sp.black, 200)
    pygame.draw.circle(surface, sp.darkgrey, (30, h-70), 15+2, 3) # strokeish
    draw_ui_circle(surface, (*sp.black, 200), (30, h-70), 30, filled=True)

    # Spring (New)
    draw_ui_circle(surface, myPalette2[1], (70, h-70), 30, filled=True)
    
    # Dynamic (New) - Gold
    draw_ui_circle(surface, sp.gold, (110, h-70), 30, filled=True)
    
    # Drag (New) - Grey
    draw_ui_circle(surface, sp.grey, (150, h-70), 30, filled=True)

def draw_ui_circle(surface, color, center, diameter, filled=True):
    radius = diameter // 2
    if len(color) == 4: # RGBA
        # Need temp surface
        surf = pygame.Surface((diameter, diameter), pygame.SRCALPHA)
        pygame.draw.circle(surf, color, (radius, radius), radius)
        surface.blit(surf, (center[0]-radius, center[1]-radius))
    else:
        # Solid
        pygame.draw.circle(surface, color, center, radius)

def ui_pressed(mx, my):
    global attractor_mode, attractors, particles, spring_pairs
    h = HEIGHT
    
    # Logic from Processing
    if math.hypot(mx - 30, my - (h-30)) < 15:
        attractor_mode = "Attract"
        return True
    
    if math.hypot(mx - 70, my - (h-30)) < 15:
        attractor_mode = "Repel"
        return True
        
    if math.hypot(mx - 30, my - (h-70)) < 15:
        attractor_mode = "Blackhole"
        return True
    
    if math.hypot(mx - 70, my - (h-70)) < 15:
        attractor_mode = "Spring"
        return True
        
    if math.hypot(mx - 110, my - (h-70)) < 15:
        attractor_mode = "Dynamic"
        return True
        
    if math.hypot(mx - 150, my - (h-70)) < 15:
        attractor_mode = "Drag"
        return True

    if math.hypot(mx - 110, my - (h-30)) < 15:
        attractor_mode = "Particle"
        return True
        
    if math.hypot(mx - 150, my - (h-30)) < 15:
        attractors.clear()
        return True
        
    if math.hypot(mx - 190, my - (h-30)) < 15:
        particles.clear()
        spring_pairs.clear()
        return True
        
    return False

# --- Splash Screen Logic ---
loading_value = 0
random_seed = random.uniform(0, 100)
splash_start_time = 0
program_loaded = False 
splash_mode = True

def run_splash():
    global loading_value, random_seed, splash_mode, program_loaded, splash_start_time
    
    screen.fill(sp.black)
    
    current_time_sec = pygame.time.get_ticks() / 1000.0
    
    # Loading screen with squares animation
    
    if current_time_sec > 2:
        program_loaded = True
        splash_mode = False
        # One time setup after splash
        draw_background_clear()
        return

    # Loading Squares Animation
    # background(0) - done
    # fill(255)
    
    cx, cy = WIDTH//2, HEIGHT//2
    
    # Loop -1 to 1 by 0.5
    for ix in [-1, -0.5, 0, 0.5, 1]:
        for iy in [-1, -0.5, 0, 0.5, 1]:
             # blockSize = (sin(((ix+iy)*-0.4) + (millis()/300)) * 20) + 17;
             val = ((ix + iy) * -0.4) + (pygame.time.get_ticks() / 300.0)
             bs = (math.sin(val) * 20) + 17
             
             # rect((width/2) + (ix*50), height/2 + (iy*50), blockSize, blockSize);
             # Processing defaults to CENTER here
             rx = cx + (ix * 50)
             ry = cy + (iy * 50)
             
             pygame.draw.rect(screen, sp.white, (rx - bs/2, ry - bs/2, bs, bs))
             
    # Loading Text
    # float randomIncrease = (((sin(randomSeed + (millis() / 1000)) / 2) + 0.5)/3);
    val = random_seed + (pygame.time.get_ticks() / 1000.0)
    r_inc = (((math.sin(val) / 2) + 0.5) / 3)
    loading_value += r_inc
    loading_value = min(loading_value, 99)
    
    txt = font_bold.render(f"{int(loading_value)}%", True, sp.white)
    text_rect = txt.get_rect(center=(WIDTH//2, HEIGHT//2 + 150))
    screen.blit(txt, text_rect)

def draw_background_clear():
    # Called once when entering main program
    screen.fill(myPalette[0])

# --- Main Setup ---
particles.append(Particle(WIDTH/2, 0, 0, 1))

# --- Main Loop ---
running = True

# Surface for trails
# Processing: rect(0, 0, width, height) with fill(myPalette[0], 70)
trail_surface = pygame.Surface(SCREEN_SIZE, pygame.SRCALPHA)
trail_surface.fill((*myPalette[0], 70)) 

while running:
    # Event Handling
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
            
        if not splash_mode:
            if event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = pygame.mouse.get_pos()
                if not ui_pressed(mx, my):
                    is_mouse_pressed = True
                    # Check attractor grab
                    grabbed_attractor = None
                    for attr in attractors:
                        if math.hypot(mx - attr.x, my - attr.y) < 15:
                            if attractor_mode in ["Attract", "Repel", "Blackhole", "Drag"]:
                                attr.mode = attractor_mode
                            grabbed_attractor = attr
                            break
                    
                    if grabbed_attractor is None:
                        if attractor_mode in ["Attract", "Repel", "Blackhole", "Drag"]:
                            attractors.append(Attractor(mx, my, attractor_mode))
                        elif attractor_mode == "Spring":
                            spring_pairs.append(SpringPair(mx, my))
                        elif attractor_mode == "Dynamic":
                            attractors.append(DynamicAttractor(mx, my))

            
            elif event.type == pygame.MOUSEBUTTONUP:
                is_mouse_pressed = False
                grabbed_attractor = None
                
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1: attractor_mode = "Attract"
                if event.key == pygame.K_2: attractor_mode = "Repel"
                if event.key == pygame.K_3: attractor_mode = "Particle"
                if event.key == pygame.K_4: attractor_mode = "Blackhole"
                if event.key == pygame.K_5: attractor_mode = "Spring"
                if event.key == pygame.K_6: attractor_mode = "Dynamic"
                if event.key == pygame.K_7: attractor_mode = "Drag"
                if event.key == pygame.K_c:
                    particles.clear()
                    attractors.clear()
                    spring_pairs.clear()

    # Draw Loop
    if splash_mode:
        run_splash()
    else:
        # Trail Effect (Semi-transparent background over previous frame)
        screen.blit(trail_surface, (0, 0))
        
        # Draw Background Grid
        bg_layer(screen)
        
        # Mouse Interaction Logic
        mx, my = pygame.mouse.get_pos()
        
        # Dragging
        if is_mouse_pressed and grabbed_attractor:
            grabbed_attractor.x = mx
            grabbed_attractor.y = my
            
        # Adding Particles
        if is_mouse_pressed and not grabbed_attractor and attractor_mode == "Particle":
            particles.append(Particle(mx, my, 0, 0))
        if is_mouse_pressed and not grabbed_attractor and attractor_mode == "Spring":
             # Limit spring creation rate if needed, or allow stream?
             # For spring pair, one click = one pair usually better than stream.
             # But Particle is stream. Let's make Spring stream too?
             # If stream, we get LOTS of pairs. Maybe better to add on MOUSEBUTTONDOWN only?
             # I added it to MOUSEBUTTONDOWN logic above. So here strict Particle mode.
             pass
            
        # Update/Render Particles
        for p in particles:
            p.move()
            p.render(screen)

        # Update/Render Spring Pairs
        # Use a list copy to allow removal during iteration if using remove()
        # but update() returns False if dead.
        active_springs = []
        for sp_pair in spring_pairs:
            alive = sp_pair.update()
            if alive:
                sp_pair.render(screen)
                active_springs.append(sp_pair)
        spring_pairs = active_springs
            
        # Update/Render Attractors
        for a in attractors:
            if isinstance(a, DynamicAttractor):
                a.move(attractors)
            a.render(screen)
            a.spawn_fields()
            
        # Cursor Indicator
        cursor_color = sp.black
        if attractor_mode == "Attract": cursor_color = myPalette[2]
        if attractor_mode == "Repel": cursor_color = myPalette2[2]
        if attractor_mode == "Particle": cursor_color = myPalette[4]
        if attractor_mode == "Blackhole": cursor_color = sp.black
        if attractor_mode == "Spring": cursor_color = myPalette2[1]
        if attractor_mode == "Dynamic": cursor_color = sp.gold
        if attractor_mode == "Drag": cursor_color = sp.grey
        
        pygame.draw.circle(screen, cursor_color, (mx, my), 5)
        
        # UI
        draw_ui(screen)

    pygame.display.flip()
    clock.tick(FPS)

pygame.quit()
sys.exit()
