import numpy as np
import pygame
from render import board_init, board_init ,game_mode,add_caption,catch_input,refresh_board,choose_first_player,game_init
from constants import SIZE, EMPTY, RED, BLUE
from rules import drop_piece, check_win
from agents import agent
import random
import sys
def create_board():
    return np.zeros((SIZE, SIZE, SIZE), dtype=int)

def print_board(board):
    for z in reversed(range(SIZE)):
        print(f"Level {z}:")
        for y in range(SIZE):
            row = ''.join(['.' if board[z][y][x]==EMPTY else 'R' if board[z][y][x]==RED else 'B' for x in range(SIZE)])
            print(row)
        print()

def main(): 
    # Initialize pygame
    pygame.init()
    game_init()
    
    while True:
        mode=game_mode()
        if mode=="PVP":
            game_steps=0
            board=create_board()
            board_init()
            turn = RED
            while True:
                player_name = "Red" if turn == RED else "Blue"
                if turn==RED and game_steps<SIZE**3:
                    game_steps+=1

                    
                    move_x,move_y,turn_page=catch_input()
                    add_caption(f"{player_name} move ({move_x}, {move_y})")
                    if turn_page:
                        break
                    z=0
                    
                    is_full,z= drop_piece(board, move_y, move_x, turn)
                    if is_full:
                        add_caption("Column full!")
                        
                        continue
                    if check_win(board, turn,(z,move_y,move_x)):
                        add_caption(f"{player_name} wins!")
                        refresh_board(move_x,move_y,turn)
                        pygame.time.wait(2000)
                        break
                    refresh_board(move_x,move_y,turn)
                elif turn==BLUE and game_steps<SIZE**3:
                    game_steps+=1
                    
                    turn = BLUE  
                    
                    move_x,move_y,turn_page=catch_input()
                    add_caption(f"{player_name} move ({move_x}, {move_y})")
                    if turn_page:
                        break
                    z=0
                    
                    is_full,z= drop_piece(board, move_y, move_x, turn)
                    if is_full:
                        add_caption("Column full!")
                        
                        continue
                    if check_win(board, turn,(z,move_y,move_x)):
                        add_caption(f"{player_name} wins!")
                        refresh_board(move_x,move_y,turn)
                        pygame.time.wait(2000)
                        break
                    refresh_board(move_x,move_y,turn)
                else:
                    add_caption("Game over!")
                    pygame.time.wait(2000)
                    break
                turn = RED if turn == BLUE else BLUE
        elif mode=="PVA":
            game_steps=0
            first_player,flag=choose_first_player()
            if flag:
                continue
            board=create_board()
            board_init()
            turn = first_player
            while True:
                
                player_name = "Red" if turn == RED else "Blue"
                if turn==RED and game_steps<SIZE**3:
                    game_steps+=1
                    move_x,move_y,turn_page=catch_input()
                    add_caption(f"{player_name} move ({move_x}, {move_y})")
                    if turn_page:
                        break
                    z=0
                    
                    is_full,z= drop_piece(board, move_y, move_x, turn)
                    if is_full:
                        add_caption("Column full!")
                        
                        continue
                    if check_win(board, turn,(z,move_y,move_x)):
                        add_caption(f"{player_name} wins!")
                        refresh_board(move_x,move_y,turn)
                        pygame.time.wait(2000)
                        break
                    refresh_board(move_x,move_y,turn)
                elif turn==BLUE and game_steps<SIZE**3:
                    game_steps+=1
                    y, x =agent(board.flatten(),turn)
                    add_caption(f"{player_name} move ({x}, {y})")
                    is_full,z= drop_piece(board, y, x, turn)
                    if is_full:
                        
                        y_array,x_array=np.where(board[SIZE-1]==0)
                        random_index = random.randint(0, len(x_array)-1)
                        x = x_array[random_index]
                        y = y_array[random_index]
                        add_caption(f"Column full!\n try random move{x}, {y} rewards: -1000.0")
                        _,z=drop_piece(board, y, x, turn)
                        
                    if check_win(board, turn,(z,y,x)):
                        add_caption(f"{player_name} wins!")
                        refresh_board(x,y,turn)
                        pygame.time.wait(2000)
                        break
                    refresh_board(x,y,turn)
                else:
                    add_caption("Game over!")
                    pygame.time.wait(2000)
                    break
                turn = RED if turn == BLUE else BLUE
        elif mode=="AVA":
            board=create_board()
            board_init()
            turn = RED
            game_steps=0
            while True:
                
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        sys.exit()
                player_name = "Red" if turn == RED else "Blue"
                if turn==RED and game_steps<SIZE**3:
                    game_steps+=1
                    y, x =agent(board.flatten(),turn)
                    add_caption(f"{player_name} move ({x}, {y}) rewards:0")
                    is_full,z= drop_piece(board, y, x, turn)
                    if is_full:
                        
                        y_array,x_array=np.where(board[SIZE-1]==0)
                        random_index = random.randint(0, len(x_array)-1)
                        x = x_array[random_index]
                        y = y_array[random_index]
                        
                        add_caption(f"Column full!\n Try random move ({x}, {y}) - Reward: -1000.0")
                        _,z=drop_piece(board, y, x, turn)
                        
                    if check_win(board, turn,(z,y,x)):
                        add_caption(f"{player_name} wins! rewards:1.0")
                        refresh_board(x,y,turn)
                        pygame.time.wait(2000)
                        break
                    refresh_board(x,y,turn)
                    pygame.time.wait(1000)
                elif turn==BLUE and game_steps<SIZE**3:
                    game_steps+=1
                    y, x =agent(board.flatten(),turn)
                    add_caption(f"{player_name} move ({x}, {y}) rewards:0")
                    is_full,z= drop_piece(board, y, x, turn)
                    if is_full:
                        
                        y_array,x_array=np.where(board[SIZE-1]==0)
                        random_index = random.randint(0, len(x_array)-1)
                        x = x_array[random_index]
                        y = y_array[random_index]
                        add_caption(f"Column full!\n Try random move ({x}, {y}) - Reward: -1000.0")
                        _,z=drop_piece(board, y, x, turn)
                        
                    if check_win(board, turn,(z,y,x)):
                        add_caption(f"{player_name} wins! rewards:1.0")
                        refresh_board(x,y,turn)
                        pygame.time.wait(2000)
                        break
                    refresh_board(x,y,turn)
                    pygame.time.wait(1000)
                else:
                    add_caption(f"Game over! rewards:-0.5")
                    pygame.time.wait(2000)
                    break
                turn = RED if turn == BLUE else BLUE
    
if __name__ == "__main__":
    main()
