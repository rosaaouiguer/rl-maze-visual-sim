"""
visual_simulator.py  —  RL Maze Visual Simulator (Project 15, Slot 5)
Run:  python visual_simulator.py
Requires:  pip install pygame numpy matplotlib
"""
import pygame, numpy as np, random, heapq, time, sys, os, json
import matplotlib
matplotlib.use("Agg")          # off-screen — no Tk conflict with pygame
import matplotlib.pyplot as plt
from collections import deque

# ── Colours ────────────────────────────────────────────────────────────────
C = dict(
    BG=(30,30,40), PANEL=(20,20,30), WALL=(44,62,80), FREE=(236,240,241),
    START=(39,174,96), GOAL=(231,76,60), AGENT=(52,152,219), QL=(230,126,34),
    COIN=(241,196,15), TEXT=(220,220,220), BTN=(52,73,94), BTN_H=(44,62,80),
)

ALGO_COLORS = {
    "A*":        (52,152,219),
    "Q-Learning":(230,126,34),
    "SARSA":     (155,89,182),
    "e-Decay QL":(26,188,156),
    "DQN":       (231,76,60),
}
ALGO_HEX = {
    "A*":        "#3498DB",
    "Q-Learning":"#E67E22",
    "SARSA":     "#9B59B6",
    "e-Decay QL":"#1ABC9C",
    "DQN":       "#E74C3C",
}
ALGOS = ["A*","Q-Learning","SARSA","e-Decay QL","DQN"]

# ── Sprite loader ──────────────────────────────────────────────────────────
_sprite_cache: dict = {}

def load_sprite(name: str, size: int):
    """Load sprites/<name>.png scaled to size×size. Returns None if file missing."""
    key = (name, size)
    if key in _sprite_cache:
        return _sprite_cache[key]
    p = os.path.join("sprites", f"{name}.png")
    if os.path.exists(p):
        img = pygame.image.load(p).convert_alpha()
        img = pygame.transform.scale(img, (size, size))
        _sprite_cache[key] = img
        return img
    _sprite_cache[key] = None
    return None

def draw_cell(screen, name: str, fallback_color, rect, cell: int):
    spr = load_sprite(name, cell)
    if spr:
        screen.blit(spr, (rect.x, rect.y))
    else:
        pygame.draw.rect(screen, fallback_color, rect)

# ── Maze generator (Recursive Backtracker) ──────────────────────────────────
def gen_maze(rows, cols, seed=None, loops=0.05):
    rng = np.random.default_rng(seed)
    H, W = 2*rows+1, 2*cols+1
    m = np.ones((H, W), dtype=np.int8)
    vis = np.zeros((rows, cols), dtype=bool)
    stack = [(0, 0)]; vis[0,0] = True; m[1,1] = 0
    dirs = [(-1,0),(1,0),(0,-1),(0,1)]
    while stack:
        r, c = stack[-1]; d = dirs.copy(); rng.shuffle(d); moved = False
        for dr, dc in d:
            nr, nc = r+dr, c+dc
            if 0<=nr<rows and 0<=nc<cols and not vis[nr,nc]:
                m[2*r+1+dr, 2*c+1+dc] = 0; m[2*nr+1, 2*nc+1] = 0
                vis[nr,nc] = True; stack.append((nr,nc)); moved = True; break
        if not moved: stack.pop()
    if loops > 0:
        for r in range(rows-1):
            for c in range(cols-1):
                if rng.random() < loops:
                    dr, dc = rng.choice([(1,0),(0,1)])
                    m[2*r+1+dr, 2*c+1+dc] = 0
    m[0,0]=0; m[H-1,W-1]=0; m[1,0]=0; m[H-2,W-1]=0
    return m

# ── Environment ────────────────────────────────────────────────────────────
class Env:
    ACTS = [(-1,0),(1,0),(0,-1),(0,1)]
    R_GOAL=100; R_STEP=-1; R_WALL=-5

    def __init__(self, maze, coins=None):
        self.maze=maze; self.H,self.W=maze.shape
        self.start=(0,0); self.goal=(self.H-1,self.W-1)
        self.state=self.start
        self.coins=set(coins or []); self._init_coins=frozenset(self.coins)
    def reset(self):
        self.state=self.start; self.coins=set(self._init_coins); return self.state
    def step(self, a):
        dr,dc = self.ACTS[a]; nr,nc = self.state[0]+dr, self.state[1]+dc
        if not(0<=nr<self.H and 0<=nc<self.W) or self.maze[nr,nc]==1:
            return self.state, self.R_WALL, False
        self.state=(nr,nc); r=self.R_STEP
        if self.state in self.coins: r+=10; self.coins.discard(self.state)
        if self.state==self.goal: return self.state, r+self.R_GOAL, True
        return self.state, r, False
    def free(self):
        return [(r,c) for r in range(self.H) for c in range(self.W) if self.maze[r,c]==0]

# ── A* ─────────────────────────────────────────────────────────────────────
def astar(env):
    s, g = env.start, env.goal
    def h(n): return abs(n[0]-g[0])+abs(n[1]-g[1])
    heap = [(h(s),0,s,None)]; came={}; gs={s:0}; closed=set()
    while heap:
        f,g_,n,p = heapq.heappop(heap)
        if n in closed: continue
        closed.add(n); came[n]=p
        if n==g:
            path=[]; cur=n
            while cur: path.append(cur); cur=came[cur]
            return path[::-1]
        for dr,dc in Env.ACTS:
            nr,nc = n[0]+dr, n[1]+dc
            if 0<=nr<env.H and 0<=nc<env.W and env.maze[nr,nc]==0:
                nb=(nr,nc); tg=g_+1
                if tg<gs.get(nb,1e9): gs[nb]=tg; heapq.heappush(heap,(tg+h(nb),tg,nb,n))
    return []

# ── RL algorithms ──────────────────────────────────────────────────────────
def train_ql(env, episodes=1500, lr=0.1, gamma=0.99, eps=1.0, decay=0.997, emin=0.01):
    Q=np.zeros((env.H,env.W,4)); rewards=[]
    for _ in range(episodes):
        s=env.reset(); total=0
        for __ in range(env.H*env.W*8):
            a = random.randint(0,3) if random.random()<eps else int(np.argmax(Q[s[0],s[1]]))
            ns,r,d = env.step(a)
            Q[s[0],s[1],a] += lr*(r+(0 if d else gamma*np.max(Q[ns[0],ns[1]]))-Q[s[0],s[1],a])
            s=ns; total+=r
            if d: break
        rewards.append(total); eps=max(emin,eps*decay)
    return Q, rewards

def train_sarsa(env, episodes=1500, lr=0.1, gamma=0.99, eps=1.0, decay=0.997, emin=0.01):
    Q=np.zeros((env.H,env.W,4)); rewards=[]
    def pick(s,e): return random.randint(0,3) if random.random()<e else int(np.argmax(Q[s[0],s[1]]))
    for _ in range(episodes):
        s=env.reset(); a=pick(s,eps); total=0
        for __ in range(env.H*env.W*8):
            ns,r,d=env.step(a); na=pick(ns,eps)
            Q[s[0],s[1],a] += lr*(r+(0 if d else gamma*Q[ns[0],ns[1],na])-Q[s[0],s[1],a])
            s=ns; a=na; total+=r
            if d: break
        rewards.append(total); eps=max(emin,eps*decay)
    return Q, rewards

def train_edecay(env, episodes=1500, lr=0.1, gamma=0.99, eps=1.0, decay=0.990, emin=0.01):
    return train_ql(env, episodes, lr, gamma, eps, decay, emin)

def train_dqn(env, episodes=1500, lr=0.005, gamma=0.99, eps=1.0, decay=0.997, emin=0.01):
    n=env.H*env.W; W=np.zeros((n,4)); replay=deque(maxlen=2000); rewards=[]
    def feat(s): f=np.zeros(n); f[s[0]*env.W+s[1]]=1.0; return f
    def qv(s): return W.T@feat(s)
    def pick(s,e): return random.randint(0,3) if random.random()<e else int(np.argmax(qv(s)))
    for _ in range(episodes):
        s=env.reset(); total=0
        for __ in range(env.H*env.W*8):
            a=pick(s,eps); ns,r,d=env.step(a)
            replay.append((s,a,r,ns,d)); s=ns; total+=r
            if len(replay)>=32:
                for bs,ba,br,bns,bd in random.sample(replay,32):
                    tgt=br+(0 if bd else gamma*np.max(qv(bns)))
                    W[:,ba] += lr*(tgt-qv(bs)[ba])*feat(bs)
            if d: break
        rewards.append(total); eps=max(emin,eps*decay)
    Q=np.zeros((env.H,env.W,4))
    for r in range(env.H):
        for c in range(env.W): Q[r,c]=qv((r,c))
    return Q, rewards

def ql_path(env, Q, maxs=500):
    s=env.reset(); path=[s]; visited={s}
    for _ in range(maxs):
        a=int(np.argmax(Q[s[0],s[1]])); s,_,d=env.step(a); path.append(s)
        if d: break
        if s in visited: break   # cycle guard
        visited.add(s)
    return path

# ── Export: plot images (matching notebook style) ──────────────────────────
_DARK_BG = '#1a1a2e'

def _apply_dark_style(fig, ax_list):
    fig.patch.set_facecolor(_DARK_BG)
    for ax in (ax_list if hasattr(ax_list,'__iter__') else [ax_list]):
        ax.set_facecolor(_DARK_BG)
        ax.tick_params(colors='#ccc')
        for spine in ax.spines.values(): spine.set_color('#555')
        ax.xaxis.label.set_color('#ccc'); ax.yaxis.label.set_color('#ccc')
        ax.title.set_color('#eee')

def _maze_rgba(env):
    H,W=env.H,env.W; bg=np.zeros((H,W,4))
    for r in range(H):
        for c in range(W):
            bg[r,c] = [0.17,0.24,0.31,1.] if env.maze[r,c]==1 else [0.93,0.94,0.95,1.]
    return bg

def export_learning_curve(algo, rewards, train_ms, save_dir="exports"):
    os.makedirs(save_dir, exist_ok=True)
    ts=time.strftime("%Y%m%d_%H%M%S")
    tag=algo.replace(" ","_").replace("*","star")

    fig, ax = plt.subplots(figsize=(9,4))
    _apply_dark_style(fig, ax)
    ep = np.arange(1, len(rewards)+1)
    ax.plot(ep, rewards, alpha=0.25, color=ALGO_HEX.get(algo,"#aaa"), lw=1, label='Raw')
    if len(rewards) >= 20:
        w = max(1, len(rewards)//50)
        sm = np.convolve(rewards, np.ones(w)/w, mode='valid')
        ax.plot(np.arange(w, len(rewards)+1), sm,
                color=ALGO_HEX.get(algo,"#aaa"), lw=2, label=f'Smoothed (w={w})')
    ax.axhline(0, color='white', alpha=0.15, lw=0.8)
    ax.set_xlabel('Episode'); ax.set_ylabel('Total reward')
    ax.set_title(f'{algo} — Learning Curve  ({train_ms:.0f} ms training)')
    ax.legend(facecolor='#2a2a3e', labelcolor='#ccc', framealpha=0.8)
    plt.tight_layout()
    out = os.path.join(save_dir, f"learning_curve_{tag}_{ts}.png")
    fig.savefig(out, dpi=140, bbox_inches='tight'); plt.close(fig)
    return out

def export_path_plot(algo, env, path, coins, train_ms, save_dir="exports"):
    os.makedirs(save_dir, exist_ok=True)
    ts=time.strftime("%Y%m%d_%H%M%S")
    tag=algo.replace(" ","_").replace("*","star")
    H,W=env.H,env.W; path_set=set(path)
    col=ALGO_HEX.get(algo,"#3498DB")
    reached = path and path[-1]==env.goal
    coins_hit = len(coins & path_set)
    subtitle = f"{algo}  (path={len(path)-1}, coins={coins_hit})" if coins else f"{algo}  (path={len(path)-1})"

    fig, ax = plt.subplots(figsize=(6,6))
    _apply_dark_style(fig, ax)
    ax.imshow(_maze_rgba(env), origin='upper', interpolation='nearest')

    # Coloured path overlay
    overlay = np.zeros((H,W,4))
    for (r,c) in path:
        if (r,c) not in (env.start, env.goal):
            import matplotlib.colors as mc
            overlay[r,c] = mc.to_rgba(col, alpha=0.72)
    ax.imshow(overlay, origin='upper', interpolation='nearest')

    # Coins
    for (r,c) in coins:
        ax.add_patch(plt.Circle((c, r), .3, color='#F1C40F',
                                alpha=1. if (r,c) in path_set else .3, zorder=6))
        ax.text(c, r, '★', ha='center', va='center', fontsize=7, color='#7D6608', zorder=7)

    ax.plot(env.start[1], env.start[0], 's', color='#27AE60', markersize=14, zorder=10)
    ax.plot(env.goal[1],  env.goal[0],  '*', color='#E74C3C', markersize=16, zorder=10)
    ax.set_xlim(-.5, W-.5); ax.set_ylim(H-.5, -.5)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(subtitle + ('  ✓' if reached else '  ✗ no goal'), color='#eee', fontsize=11)
    plt.tight_layout()
    out = os.path.join(save_dir, f"path_{tag}_{ts}.png")
    fig.savefig(out, dpi=140, bbox_inches='tight'); plt.close(fig)
    return out

def export_qheatmap(algo, env, Q, save_dir="exports"):
    os.makedirs(save_dir, exist_ok=True)
    ts=time.strftime("%Y%m%d_%H%M%S")
    tag=algo.replace(" ","_").replace("*","star")
    H,W=env.H,env.W
    qmap=np.full((H,W),np.nan)
    for r in range(H):
        for c in range(W):
            if env.maze[r,c]==0: qmap[r,c]=np.max(Q[r,c])

    fig, ax = plt.subplots(figsize=(6,6))
    _apply_dark_style(fig, ax)
    ax.imshow(_maze_rgba(env), origin='upper', interpolation='nearest')
    masked = np.ma.masked_invalid(qmap)
    im = ax.imshow(masked, origin='upper', cmap='plasma', interpolation='nearest', alpha=0.8)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Max Q-value')
    cb.ax.yaxis.label.set_color('#ccc'); cb.ax.tick_params(colors='#ccc')
    arrows=['↑','↓','←','→']
    for r in range(H):
        for c in range(W):
            if env.maze[r,c]==0 and (r,c)!=env.goal:
                ax.text(c,r,arrows[int(np.argmax(Q[r,c]))],
                        ha='center',va='center',fontsize=7,color='white',alpha=0.7)
    ax.plot(env.start[1],env.start[0],'s',color='#27AE60',markersize=14,zorder=10)
    ax.plot(env.goal[1], env.goal[0], '*',color='#E74C3C',markersize=16,zorder=10)
    ax.set_title(f'{algo} — Q-value Heatmap', color='#eee', fontsize=11)
    ax.axis('off'); plt.tight_layout()
    out = os.path.join(save_dir, f"qheatmap_{tag}_{ts}.png")
    fig.savefig(out, dpi=140, bbox_inches='tight'); plt.close(fig)
    return out

def export_screenshot(screen, algo, save_dir="exports"):
    os.makedirs(save_dir, exist_ok=True)
    ts=time.strftime("%Y%m%d_%H%M%S")
    tag=algo.replace(" ","_").replace("*","star")
    p = os.path.join(save_dir, f"screenshot_{tag}_{ts}.png")
    pygame.image.save(screen, p)
    return p

# ── pygame UI ──────────────────────────────────────────────────────────────
PANEL_W=240; SCR_W=960; SCR_H=720

def run():
    pygame.init()
    screen=pygame.display.set_mode((SCR_W,SCR_H))
    pygame.display.set_caption("RL Maze Visual Simulator — A* vs RL Algorithms")
    clock=pygame.time.Clock()
    font =pygame.font.SysFont('monospace',12)
    big  =pygame.font.SysFont('monospace',13,bold=True)
    small=pygame.font.SysFont('monospace',11)

    maze_rows=5; maze_cols=5; maze_seed=42
    algo="A*"; show_heatmap=False; show_coins=True
    speed=8; step_mode=False; coin_count=5; do_export=False

    maze=gen_maze(maze_rows,maze_cols,maze_seed)
    coins=set(); env=Env(maze)
    path=[]; Q=None; rewards_hist=[]; replay_idx=0
    running_replay=False; status="Press Train"
    train_time_ms=0; notification=""; notif_timer=0

    def new_maze():
        nonlocal maze,env,path,Q,rewards_hist,replay_idx,running_replay,status,coins
        maze=gen_maze(maze_rows,maze_cols,maze_seed)
        cells=[c for c in Env(maze).free()
               if c!=(0,0) and c!=(maze.shape[0]-1,maze.shape[1]-1)]
        rng=np.random.default_rng(maze_seed+1)
        chosen=rng.choice(len(cells),size=min(coin_count,len(cells)),replace=False)
        coins={cells[i] for i in chosen} if show_coins else set()
        env=Env(maze, coins if show_coins else None)
        path=[]; Q=None; rewards_hist=[]; replay_idx=0
        running_replay=False; status="Maze ready — press Train"

    def train():
        nonlocal path,Q,rewards_hist,replay_idx,running_replay,status,train_time_ms
        t0=time.perf_counter()
        if algo=="A*":
            env.reset(); path=astar(env); rewards_hist=[]
        elif algo=="Q-Learning":
            Q,rewards_hist=train_ql(env); env.reset(); path=ql_path(env,Q)
        elif algo=="SARSA":
            Q,rewards_hist=train_sarsa(env); env.reset(); path=ql_path(env,Q)
        elif algo=="e-Decay QL":
            Q,rewards_hist=train_edecay(env); env.reset(); path=ql_path(env,Q)
        elif algo=="DQN":
            Q,rewards_hist=train_dqn(env); env.reset(); path=ql_path(env,Q)
        train_time_ms=(time.perf_counter()-t0)*1000
        replay_idx=0; running_replay=False
        status=f"{algo}: {len(path)-1} steps | {train_time_ms:.1f}ms"
        if do_export and path:
            _do_export()

    def _do_export():
        nonlocal notification, notif_timer
        saved=[]
        if rewards_hist:
            saved.append(export_learning_curve(algo,rewards_hist,train_time_ms))
        if path:
            saved.append(export_path_plot(algo,env,path,coins,train_time_ms))
        if Q is not None:
            saved.append(export_qheatmap(algo,env,Q))
        notification=f"Saved {len(saved)} plots → exports/"; notif_timer=200

    def draw_btn(rect,label,hover=False,active=False):
        col=(39,174,96) if active else (C['BTN_H'] if hover else C['BTN'])
        pygame.draw.rect(screen,col,rect,border_radius=4)
        pygame.draw.rect(screen,(80,100,120),rect,1,border_radius=4)
        t=font.render(label,True,C['TEXT'])
        screen.blit(t,(rect[0]+(rect[2]-t.get_width())//2,
                       rect[1]+(rect[3]-t.get_height())//2))

    new_maze()
    mx=my=0

    # Button layout — returns (Rect, cmd_string) list
    def build_btns(bx, hw):
        L=[]; y=10
        L.append((pygame.Rect(bx,y,PANEL_W-20,28),"new_maze")); y+=32
        L.append((pygame.Rect(bx,y,PANEL_W-20,28),"train")); y+=32
        L.append((pygame.Rect(bx,y,PANEL_W-20,28),"replay")); y+=32
        y+=16                           # "── Algorithm ──" label gap
        for i in range(len(ALGOS)):
            row=i//2; col_=i%2
            L.append((pygame.Rect(bx+col_*(hw+4), y+row*27, hw, 23), f"algo_{i}"))
        y += 3*27+6
        y += 16                         # "── Maze / Display ──" label gap
        L.append((pygame.Rect(bx,y,hw,23),"size_up"))
        L.append((pygame.Rect(bx+hw+4,y,hw,23),"size_dn")); y+=27
        for cmd in ["toggle_heatmap","toggle_coins","toggle_export"]:
            L.append((pygame.Rect(bx,y,PANEL_W-20,23),cmd)); y+=27
        L.append((pygame.Rect(bx,y,hw,23),"speed_up"))
        L.append((pygame.Rect(bx+hw+4,y,hw,23),"speed_dn")); y+=27
        y += 16                         # "── Export ──" label gap
        L.append((pygame.Rect(bx,y,PANEL_W-20,23),"reseed")); y+=27
        L.append((pygame.Rect(bx,y,PANEL_W-20,23),"screenshot")); y+=27
        L.append((pygame.Rect(bx,y,PANEL_W-20,23),"export_now")); y+=27
        return L

    while True:
        clock.tick(60)
        mx,my=pygame.mouse.get_pos()
        if notif_timer>0: notif_timer-=1

        bx=SCR_W-PANEL_W+10; hw=(PANEL_W-20)//2-2
        btns=build_btns(bx,hw)

        for ev in pygame.event.get():
            if ev.type==pygame.QUIT: pygame.quit(); sys.exit()
            if ev.type==pygame.KEYDOWN:
                if ev.key==pygame.K_SPACE and path:
                    if step_mode: replay_idx=min(replay_idx+1,len(path)-1)
                    else: running_replay=not running_replay
                if ev.key==pygame.K_r: replay_idx=0; running_replay=False
            if ev.type==pygame.MOUSEBUTTONDOWN:
                for rect,cmd in btns:
                    if rect.collidepoint(mx,my):
                        if   cmd=="new_maze": new_maze()
                        elif cmd=="train": train()
                        elif cmd=="replay": replay_idx=0; running_replay=True
                        elif cmd.startswith("algo_"): algo=ALGOS[int(cmd[5:])]
                        elif cmd=="size_up" and maze_rows<15:
                            maze_rows+=1; maze_cols+=1; new_maze()
                        elif cmd=="size_dn" and maze_rows>2:
                            maze_rows-=1; maze_cols-=1; new_maze()
                        elif cmd=="toggle_heatmap": show_heatmap=not show_heatmap
                        elif cmd=="toggle_coins": show_coins=not show_coins; new_maze()
                        elif cmd=="toggle_step": step_mode=not step_mode
                        elif cmd=="toggle_export": do_export=not do_export
                        elif cmd=="speed_up": speed=min(30,speed+2)
                        elif cmd=="speed_dn": speed=max(1,speed-2)
                        elif cmd=="reseed":
                            maze_seed=random.randint(0,9999); new_maze()
                        elif cmd=="screenshot":
                            export_screenshot(screen,algo)
                            notification="Screenshot saved → exports/"; notif_timer=180
                        elif cmd=="export_now":
                            if path: _do_export()
                            else: notification="Train first!"; notif_timer=120

        if running_replay and not step_mode and path:
            if replay_idx<len(path)-1: replay_idx+=1
            else: running_replay=False
            clock.tick(speed)

        # ── Draw maze area ────────────────────────────────────────────────
        screen.fill(C['BG'])
        H,W=maze.shape
        mw=SCR_W-PANEL_W-20; mh=SCR_H-20
        cell=min(mw//W, mh//H)
        ox=(mw-cell*W)//2+10; oy=(SCR_H-cell*H)//2
        agent_color=ALGO_COLORS.get(algo,(52,152,219))

        # Optional Q-heatmap data
        qmap=None
        if show_heatmap and Q is not None:
            qmap=np.full((H,W),np.nan)
            for r in range(H):
                for c in range(W):
                    if maze[r,c]==0: qmap[r,c]=np.max(Q[r,c])
            qmin=np.nanmin(qmap); qmax=np.nanmax(qmap)

        for r in range(H):
            for c in range(W):
                rect=pygame.Rect(ox+c*cell, oy+r*cell, cell-1, cell-1)
                if maze[r,c]==1:
                    draw_cell(screen,'wall',C['WALL'],rect,cell-1)
                elif (r,c)==(0,0):
                    draw_cell(screen,'start',C['START'],rect,cell-1)
                elif (r,c)==(H-1,W-1):
                    draw_cell(screen,'goal',C['GOAL'],rect,cell-1)
                elif show_heatmap and qmap is not None \
                        and not np.isnan(qmap[r,c]) and qmax>qmin:
                    t=(qmap[r,c]-qmin)/(qmax-qmin)
                    pygame.draw.rect(screen,
                        (int(40+t*200),int(40+t*50),int(200-t*180)), rect)
                else:
                    draw_cell(screen,'floor',C['FREE'],rect,cell-1)

        # Coins
        if show_coins:
            coin_sz=max(6,cell//2)
            for (r,c) in coins:
                cx=ox+c*cell+cell//2; cy=oy+r*cell+cell//2
                spr=load_sprite('coin',coin_sz)
                if spr: screen.blit(spr,(cx-coin_sz//2,cy-coin_sz//2))
                else:   pygame.draw.circle(screen,C['COIN'],(cx,cy),max(3,cell//4))

        # Path line
        if path and replay_idx>0:
            for i in range(min(replay_idx,len(path)-1)):
                r0,c0=path[i]; r1,c1=path[i+1]
                pygame.draw.line(screen, agent_color,
                    (ox+c0*cell+cell//2, oy+r0*cell+cell//2),
                    (ox+c1*cell+cell//2, oy+r1*cell+cell//2), max(2,cell//5))

        # Agent
        if path:
            ar,ac=path[min(replay_idx,len(path)-1)]
            agent_sz=max(8,cell*2//3)
            cx=ox+ac*cell+cell//2; cy=oy+ar*cell+cell//2
            spr=load_sprite('agent',agent_sz)
            if spr: screen.blit(spr,(cx-agent_sz//2,cy-agent_sz//2))
            else:   pygame.draw.circle(screen,agent_color,(cx,cy),max(4,cell//3))

        # ── Panel ────────────────────────────────────────────────────────
        pygame.draw.rect(screen,C['PANEL'],(SCR_W-PANEL_W,0,PANEL_W,SCR_H))

        # Section label y positions — must mirror build_btns offsets exactly
        algo_lbl_y   = 10+3*32
        maze_lbl_y   = algo_lbl_y  + 16 + 3*27 + 6
        export_lbl_y = maze_lbl_y  + 16 + 27 + 4*27 + 27

        for ly,lt in [(algo_lbl_y,"─ Algorithm ─"),
                      (maze_lbl_y,"─ Maze / Display ─"),
                      (export_lbl_y,"─ Export ─")]:
            screen.blit(small.render(lt,True,(100,130,160)),(bx,ly))

        toggle_labels={
            "toggle_heatmap": f"Heatmap: {'ON' if show_heatmap else 'OFF'}",
            "toggle_coins":   f"Coins: {'ON' if show_coins else 'OFF'}",
            "toggle_export":  f"Auto-export: {'ON' if do_export else 'OFF'}",
        }
        toggle_state={
            "toggle_heatmap":show_heatmap,"toggle_coins":show_coins,
            "toggle_export":do_export,
        }
        static_labels={
            "new_maze":"New Maze","train":"Train","replay":"Replay ▶",
            "size_up":"Size +","size_dn":"Size -",
            "speed_up":"Speed +","speed_dn":"Speed -",
            "reseed":"Reseed Maze","screenshot":"Screenshot PNG",
            "export_now":"Export Plots",
        }

        for rect,cmd in btns:
            if cmd.startswith("algo_"):
                al=ALGOS[int(cmd[5:])]
                draw_btn(rect,al,rect.collidepoint(mx,my),al==algo)
            elif cmd in toggle_labels:
                draw_btn(rect,toggle_labels[cmd],rect.collidepoint(mx,my),toggle_state[cmd])
            else:
                draw_btn(rect,static_labels.get(cmd,cmd),rect.collidepoint(mx,my))

        # Status info block
        info=[
            f"Maze: {H}x{W}   Seed: {maze_seed}",
            f"Algo: {algo}",
            f"Speed: {speed} fps  Wall: -5",
            f"Step: {replay_idx}/{len(path)-1 if path else 0}",
            status[:32],
        ]
        for i,line in enumerate(info):
            screen.blit(font.render(line,True,C['TEXT']),(bx,SCR_H-130+i*20))

        if notif_timer>0:
            screen.blit(font.render(notification,True,(255,220,80)),(bx,SCR_H-24))

        title_txt="Maze Visual Simulator"
        tw=big.size(title_txt)[0]
        screen.blit(big.render(title_txt,True,C['TEXT']),
                    (SCR_W-PANEL_W+(PANEL_W-tw)//2, SCR_H-42))

        pygame.display.flip()

if __name__=="__main__":
    run()