import gymnasium as gym
import numpy as np
import cv2
import time

# Môi trường trò chơi
lake = ["SFFFF", "FHFHF", "FFFFF", "HFHFF", "FFFFG"]
env = gym.make(
    "FrozenLake-v1", 
    desc=lake,
    is_slippery=False, 
    render_mode="rgb_array"
)

Q = np.zeros((25, 4))
# Giống learning rate
alpha = 0.1
# hệ số discount factor mọi người vừa học
gamma = 0.99
# hệ số xác suất cho khám phá hay khai thác ở đây nha mọi người
epsilon = 1.0
# ban đầu là khám phá về sau là khai thác nên ta có 1 cái gọi là decay để giảm epsilon đi
# sau từng lần chơi nha cả lớp
decay = 0.9995

# đoạn code ghi lên hình vẽ phần text thôi nha của opencv2
def show(title, episode, step, epsilon, delay=30):
    img = cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (500, 500))
    cv2.putText(img, f"Episode: {episode}  Step: {step}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(img, f"Epsilon: {epsilon:.3f}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow(title, img)
    return cv2.waitKey(delay) & 0xFF != ord('q')

# Huấn luyện
# Sử dụng để khi mọi người bấm nút q thì thoát thôi nhá cái này không quan trọng
running = True
# huấn luyện với 10000 ep thực ra chính là 10000 lần mọi người cho con agent chơi
for ep in range(10000):
    # Mỗi lượt chơi ta khởi tạo lại màn mới
    s, _ = env.reset()
    # Cho 1 lượt chơi tối đa 100 bước đi
    for step in range(100):
        # tương đồng với việc ta xem bước này cho agent khám phá hay khai thác kinh nghiệm
        a = env.action_space.sample() if np.random.rand() < epsilon else np.argmax(Q[s])
        # ns: trạng thái mới, terminate (term): rơi vào hố hoặc đến đích, truncate: game kết thúc do hết lượt
        ns, _, term, trunc, _ = env.step(a)

        cell = lake[ns // 5][ns % 5]
        # r điểm thưởng
        r = 1 if cell == "G" else -1 if cell == "H" else 0
        # Gt = Rt + 1 + Gt + 1
        target = r + gamma * (0 if term else np.max(Q[ns]))
        # Cập nhật Q TD
        Q[s, a] += alpha * (target - Q[s, a])
        s = ns

        if ep % 100 == 0:
            # đoạn này cho ngắt giữa chừng nhá mọi người
            if not show("Training", ep + 1, step + 1, epsilon):
                running = False
                break

        if term or trunc:
            break

    if not running:
        break
    # 1 khám phá --> khai thác
    epsilon = max(0.01, epsilon * decay)

# Thử test
s, _ = env.reset()

for step in range(100):
    a = np.argmax(Q[s])
    s, _, term, trunc, _ = env.step(a)
    show("Kết quả sau khi training", ep + 1, step + 1, epsilon)
    time.sleep(0.5)
    if term or trunc:
        break