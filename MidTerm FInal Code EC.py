
import cv2, numpy as np, time
from pydobot import Dobot

#Dobot config
PORT = '/dev/ttyACM0'
dobot = Dobot(port=PORT)

def move(x, y, z, r=0): dobot.move_to(x, y, z, r)
def suck(on=False):      dobot.suck(on)

HOME = [240, 0, 150, 0]
def go_home():
    move(*HOME)
    suck(False)

# feeders 5 Pickup Locations
FEEDERS = [
    [270.06, -65.06, 0.00, 0.00],
    [270.06, -85.06, 0.00, 0.00],
    [270.06, -105.06, 0.00, 0.00],
    [270.06, -125.06, 0.00, 0.00],
    [290.06, -65.06, 0.00, 0.00],
]

# board targets like a numpad
BOARD = [
    [310, 30, 0],[310, 10, 0],[310, -10, 0],
    [290, 30, 0],[290, 10, 0],[290, -10, 0],
    [270, 30, 0],[270, 10, 0],[270, -10, 0],
]

SAFE_Z, PICK_Z, PLACE_Z = 0, -50, -45

def pick_and_place(dst, feeder):
    go_home()
    fx, fy, _, _ = feeder
    move(fx, fy, SAFE_Z);  move(fx, fy, PICK_Z)
    suck(True); time.sleep(0.2)
    move(fx, fy, SAFE_Z)

    x, y = dst[0], dst[1]
    move(x, y, SAFE_Z);   move(x, y, PLACE_Z)
    suck(False); time.sleep(0.2)
    move(x, y, SAFE_Z)
    go_home()

# OpenCV setup
CAMERA_IDX   = 2
SKIP_FRAMES  = 200
MIN_AREA     = 100
KERNEL       = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
LOWER_RED1, UPPER_RED1 = np.array([0,120,120]),   np.array([10,255,255])
LOWER_RED2, UPPER_RED2 = np.array([170,120,120]), np.array([179,255,255])
LOWER_YEL,  UPPER_YEL  = np.array([18,120,120]),  np.array([34,255,255])
CELL_CENTERS_PX = [
    (305,170),(347,170),(390,170),
    (305,210),(347,210),(390,210),
    (305,250),(347,250),(390,250),
]
ASSIGN_MAX_DIST2 = 60**2

# Minimax Game logic from github - https://github.com/Cledersonbc/tic-tac-toe-minimax


#Win patterns
WIN = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]

def winner(b):
    for a,bb,c in WIN:
        if b[a] != '_' and b[a] == b[bb] == b[c]:
            return b[a]
    return None

def legal(b): return [i for i,v in enumerate(b) if v=='_']

def minimax(b, me, turn):
    w = winner(b)
    if w == me:      return 10, None
    if w and w!=me:  return -10, None
    if '_' not in b: return 0, None
    best = (-999,None) if turn==me else (999,None)
    nxt  = 'O' if turn=='X' else 'X'
    for i in legal(b):
        b[i]=turn; s,_=minimax(b,me,nxt); b[i]='_'
        if (turn==me and s>best[0]) or (turn!=me and s<best[0]): best=(s,i)
    return best

def choose_move(b, me='O'): return minimax(b[:], me, me)[1]

def split_boxes(mask):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL, 1)
    if mask.max()==0: return []
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, fg = cv2.threshold(dist, 0.55*dist.max(), 255, 0); fg = fg.astype(np.uint8)
    unknown = cv2.subtract(mask, fg)
    _, markers = cv2.connectedComponents(fg); markers = markers+1; markers[unknown==255] = 0
    ws = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR); cv2.watershed(ws, markers)
    boxes=[]
    for label in range(2, markers.max()+1):
        comp = (markers==label).astype(np.uint8)*255
        cnts,_ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a = cv2.contourArea(c)
            if a < MIN_AREA: continue
            x,y,w,h = cv2.boundingRect(c)
            boxes.append((x,y,w,h,x+w//2,y+h//2,a))
    return boxes

def assign_to_cells(red_boxes, yel_boxes, red_symbol='X', yel_symbol='O'):
    b=['_']*9; best=[-1]*9
    def place(sym, boxes):
        for _,_,_,_,cx,cy,a in boxes:
            d2=[(cx-CELL_CENTERS_PX[i][0])**2+(cy-CELL_CENTERS_PX[i][1])**2 for i in range(9)]
            i=int(np.argmin(d2))
            if d2[i] > ASSIGN_MAX_DIST2: continue
            if a > best[i]: b[i]=sym; best[i]=a
    place(red_symbol, red_boxes)
    place(yel_symbol, yel_boxes)
    return b

# Main
def main():
    go_home()

    # Choose Sides
    choice = input("Play as X or O? [X/O]: ").strip().upper()
    human_symbol = 'X' if choice != 'O' else 'O'
    robot_symbol = 'O' if human_symbol == 'X' else 'X'
    human_color  = 'yellow' if human_symbol == 'O' else 'red'

    first = input("Who goes first? Human or Robot? [H/R]: ").strip().upper()
    starter_symbol = human_symbol if first == 'H' else robot_symbol

    cap = cv2.VideoCapture(CAMERA_IDX)
    frame = 0
    last_board = ['_']*9
    last_state = None
    robot_turn = 0
    turn_text = ""
    target = None

    while True:
        ok, img = cap.read()
        if not ok: break
        frame += 1

        if frame % SKIP_FRAMES == 0:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            red = cv2.inRange(hsv, LOWER_RED1, UPPER_RED1) | cv2.inRange(hsv, LOWER_RED2, UPPER_RED2)
            yel = cv2.inRange(hsv, LOWER_YEL, UPPER_YEL)

            red_boxes = split_boxes(red)
            yel_boxes = split_boxes(yel)

            
            symbol_for_red = human_symbol if human_color == 'red' else robot_symbol
            symbol_for_yel = human_symbol if human_color == 'yellow' else robot_symbol
            last_board = assign_to_cells(red_boxes, yel_boxes, symbol_for_red, symbol_for_yel)

            x_cnt = last_board.count('X')
            o_cnt = last_board.count('O')
            target = None

            w = winner(last_board)
            if w:
                turn_text = "Human wins" if w == human_symbol else "Robot wins"
            elif '_' not in last_board:
                turn_text = "Draw"
            else:
                counts = {'X': x_cnt, 'O': o_cnt}
                other = 'O' if starter_symbol == 'X' else 'X'

               
                side_to_move = None
                if counts[starter_symbol] == counts[other]:
                    side_to_move = starter_symbol
                elif counts[starter_symbol] == counts[other] + 1:
                    side_to_move = other

                if side_to_move is None:
                    turn_text = "State error"
                elif side_to_move == human_symbol:
                    turn_text = f"Human ({human_symbol}) to move"
                    last_state = None
                else:
                    turn_text = f"Robot ({robot_symbol}) to move"
                    target = choose_move(last_board, robot_symbol)
                    state_key = tuple(last_board)
                    if target is not None and last_state != state_key:
                        feeder = FEEDERS[robot_turn % len(FEEDERS)]
                        pick_and_place(BOARD[target], feeder)
                        robot_turn += 1
                        last_state = state_key

        
        vis = img.copy()
        for i,(cx,cy) in enumerate(CELL_CENTERS_PX):
            cv2.circle(vis, (cx,cy), 4, (255,255,255), -1)
            if last_board[i] == 'X':
                cv2.putText(vis, 'X', (cx-10, cy+10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            elif last_board[i] == 'O':
                cv2.putText(vis, 'O', (cx-10, cy+10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        if turn_text:
            cv2.putText(vis, turn_text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        if target is not None:
            tx, ty = CELL_CENTERS_PX[target]
            color = (0,0,255) if robot_symbol == 'X' else (0,255,255)
            cv2.circle(vis, (tx,ty), 18, color, 2)
            cv2.putText(vis, robot_symbol, (tx-10, ty+10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("TicTacToe + Dobot", vis)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release(); cv2.destroyAllWindows()
    go_home(); suck(False)
    dobot.close()

if __name__ == "__main__":
    main()
