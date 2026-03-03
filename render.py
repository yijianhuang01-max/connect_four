

import pygame
import sys
from constants import SIZE, EMPTY, RED, BLUE
import numpy as np
# Initialize pygame
pygame.init()

# Constants for display
GRID_SIZE = 100
MARGIN = 10
CIRCLE_RADIUS = GRID_SIZE // 3
WINDOW_WIDTH = SIZE * GRID_SIZE + (SIZE + 1) * MARGIN
WINDOW_HEIGHT = SIZE * GRID_SIZE + (SIZE + 1) * MARGIN + 100  # Extra space for captions

# Colors
BACKGROUND_COLOR = (255, 255, 255)  # White
GRID_COLOR = (0, 0, 255)  # Blue for grid
RED_COLOR = (255, 0, 0)  # Red for player 1
BLUE_COLOR = (0, 0, 255)  # Blue for player 2
EMPTY_COLOR = (200, 200, 200)  # Light gray for empty spots
BLACK = (0, 0, 0)  # Black for text

# Global variables
screen = None
font = pygame.font.SysFont(None, 24)
last_caption = ""
vertical_view=np.zeros((SIZE, SIZE), dtype=int)

def game_init():
    """
    Initialize the pygame display and return the screen object
    """
    global screen
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Connect Four 3x3x3")
    return screen


# initialize the board and render the game interface, this function will be called in main.py to render the game interface
def board_init():
    """
    initialize the board and render the game interface, this function will be called in 
    main.py to render the game interface
    """
    global screen, last_caption,vertical_view
    if screen is None:
        screen = game_init()
    last_caption = ""
    
    vertical_view=np.zeros((SIZE, SIZE), dtype=int)
    draw_plain_board()



def game_mode():
    """
return "PVP" or "PVA" or "AVA" based on the user input to determine the game mode,
P means player, A means AI agent. This function will be called in main.py to render 
the game interface,it will also return the game mode for main.py to determine the game 
flow
    """
    while True:
        screen.fill(BACKGROUND_COLOR)
        title_text = font.render("CONNECT FOUR 3*3*3", True, BLACK)
        subtitle_text = font.render("Choose Game Mode:", True, BLACK)
        
        pvp_text = font.render("[1] Player vs Player (PVP)", True, BLACK)
        pva_text = font.render("[2] Player vs AI (PVA)", True, BLACK)
        ava_text = font.render("[3] AI vs AI (AVA)", True, BLACK)
        
        screen.blit(title_text, (WINDOW_WIDTH // 2 - title_text.get_width() // 2, 20))
        screen.blit(subtitle_text, (WINDOW_WIDTH // 2 - subtitle_text.get_width() // 2, 50))
        screen.blit(pvp_text, (WINDOW_WIDTH // 2 - pvp_text.get_width() // 2, 100))
        screen.blit(pva_text, (WINDOW_WIDTH // 2 - pva_text.get_width() // 2, 140))
        screen.blit(ava_text, (WINDOW_WIDTH // 2 - ava_text.get_width() // 2, 180))
        
        pygame.display.flip()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
                
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:
                    return "PVP"
                elif event.key == pygame.K_2:
                    return "PVA"
                elif event.key == pygame.K_3:
                    return "AVA"



def add_caption(caption):
    """
add a caption to the game interface, notice the different caption should 
be put on different positions
    """
    global last_caption
    last_caption = caption
    # Clear bottom part of screen and add new caption
    caption_area = pygame.Rect(0, WINDOW_HEIGHT - 100, WINDOW_WIDTH, 100)
    pygame.draw.rect(screen, BACKGROUND_COLOR, caption_area)
    
    caption_lines = caption.split('\n') if '\n' in caption else [caption]
    for i, line in enumerate(caption_lines):
        caption_surface = font.render(line, True, BLACK)
        screen.blit(caption_surface, (WINDOW_WIDTH // 2 - caption_surface.get_width() // 2, WINDOW_HEIGHT - 80 + i * 30))
    
    pygame.display.flip()

def catch_input():
    """
catch the chess position from the click event, it will return the chess position(x,y).
 x and y varies from 0 to 3, and must be int.
    """
    
    while True:
        for event in pygame.event.get():   
            if event.type == pygame.QUIT:
                
                return None,True
            if event.type == pygame.MOUSEBUTTONDOWN:
                x, y = pygame.mouse.get_pos()
                
                # Check if click is within the board area (not in caption area)
                if y < WINDOW_HEIGHT - 100:
                    # Calculate column based on x position
                    col = (x - MARGIN) // (GRID_SIZE + MARGIN)
                    
                    # Calculate row based on y position
                    row = (y - MARGIN) // (GRID_SIZE + MARGIN)
                    
                    # Validate coordinates
                    if 0 <= col < SIZE and 0 <= row < SIZE:
                        return col,row,False



def refresh_board(x,y,player):
    """
    refresh the board based on the board array and the caption, notice the 
caption is transient and should be flashed every turn.
    """
    draw_board(x,y,player)
    # Re-display the last caption
    if last_caption:
        add_caption(last_caption)


def draw_board(x,y,player):
    """Draw the board on the screen"""
    global vertical_view
    screen.fill(BACKGROUND_COLOR)
    
    # For each (x, y) position, draw all pieces in the vertical column
    for row in range(SIZE):
        for col in range(SIZE):
            # Calculate base position
            pos_x = MARGIN + col * (GRID_SIZE + MARGIN) + GRID_SIZE // 2
            pos_y = MARGIN + row * (GRID_SIZE + MARGIN) + GRID_SIZE // 2
            
            # Draw grid cell background
            rect_x = MARGIN + col * (GRID_SIZE + MARGIN)
            rect_y = MARGIN + row * (GRID_SIZE + MARGIN)
            pygame.draw.rect(screen, EMPTY_COLOR, (rect_x, rect_y, GRID_SIZE, GRID_SIZE))
            
            #adjust the vertical view based on the x,y and the player
            if row==y and col==x:    
                vertical_view[row][col] = player
            if vertical_view[row][col]==RED:
                pygame.draw.circle(screen, RED_COLOR, (pos_x, pos_y), CIRCLE_RADIUS)
            elif vertical_view[row][col]==BLUE:
                pygame.draw.circle(screen, BLUE_COLOR, (pos_x, pos_y), CIRCLE_RADIUS)
            # Draw grid border
            pygame.draw.rect(screen, GRID_COLOR, (rect_x, rect_y, GRID_SIZE, GRID_SIZE), 2)
    
    pygame.display.flip()

def draw_plain_board():
    """Draw the board on the screen"""
    global vertical_view
    screen.fill(BACKGROUND_COLOR)
    
    # For each (x, y) position, draw all pieces in the vertical column
    for row in range(SIZE):
        for col in range(SIZE):
            
            # Draw grid cell background
            rect_x = MARGIN + col * (GRID_SIZE + MARGIN)
            rect_y = MARGIN + row * (GRID_SIZE + MARGIN)
            pygame.draw.rect(screen, EMPTY_COLOR, (rect_x, rect_y, GRID_SIZE, GRID_SIZE))
            # Draw grid border
            pygame.draw.rect(screen, GRID_COLOR, (rect_x, rect_y, GRID_SIZE, GRID_SIZE), 2)
    
    pygame.display.flip()
def choose_first_player():
    """
    choose the first player for PVA mode, it will return RED or BLUE based on the 
    user input,RED means human player goes first, BLUE means AI agent goes first
    """
    while True:
        screen.fill(BACKGROUND_COLOR)
        title_text = font.render("PvA Mode - Choose First Player", True, BLACK)
        red_choice = font.render("[R] Human (Red) goes first", True, RED_COLOR)
        blue_choice = font.render("[B] AI (Blue) goes first", True, BLUE_COLOR)
        
        screen.blit(title_text, (WINDOW_WIDTH // 2 - title_text.get_width() // 2, 50))
        screen.blit(red_choice, (WINDOW_WIDTH // 2 - red_choice.get_width() // 2, 120))
        screen.blit(blue_choice, (WINDOW_WIDTH // 2 - blue_choice.get_width() // 2, 160))
        
        pygame.display.flip()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None,True
                
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    return RED,False
                elif event.key == pygame.K_b:
                    return BLUE,False