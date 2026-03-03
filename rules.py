from constants import SIZE, EMPTY, RED, BLUE
def drop_piece(board, y, x, player):
    for z in range(SIZE):
        if board[z][y][x] == EMPTY:
            board[z][y][x] = player
            return False, z
    return True, None  #column full
def _drop_piece(board, y,x):
    for z in range(SIZE):
        if board[z][y][x] == EMPTY:
            return False, z
    return True, None  #column full
def check_diagonals(board, player,current_piece):
    if current_piece[0]==current_piece[1]:
        if all(board[i][i][current_piece[2]] == player for i in range(SIZE)):
            return True
    elif current_piece[0]+current_piece[1]==SIZE-1:
        if all(board[i][SIZE-1-i][current_piece[2]] == player for i in range(SIZE)):
            return True
    if current_piece[1]==current_piece[2]:
        if all(board[current_piece[0]][i][i] == player for i in range(SIZE)):
            return True
    elif current_piece[1]+current_piece[2]==SIZE-1:
        if all(board[current_piece[0]][i][SIZE-1-i] == player for i in range(SIZE)):
            return True
    if current_piece[0]==current_piece[2]:
        if all(board[i][current_piece[1]][i] == player for i in range(SIZE)):
            return True
    elif current_piece[0]+current_piece[2]==SIZE-1:
        if all(board[SIZE-1-i][current_piece[1]][i] == player for i in range(SIZE)):
            return True
    return False
def check_axis(board, player,current_piece):
    if all(board[current_piece[0]][current_piece[1]][i] == player for i in range(SIZE)):
        return True
    if all(board[current_piece[0]][i][current_piece[2]] == player for i in range(SIZE)):
        return True
    if all(board[i][current_piece[1]][current_piece[2]] == player for i in range(SIZE)):
        return True
    return False
def check_win(board, player,current_piece):
    if check_diagonals(board, player,current_piece):
        return True
    elif check_axis(board, player,current_piece):
        return True 
    return False
