import time

class Timer:
    def __init__(self):
        self.start_time = None
        self.elapsed_time = 0
        self.is_running = False

    def start(self):
        if not self.is_running:
            self.start_time = time.time() - self.elapsed_time
            self.is_running = True
            print("Timer started.")

    def pause(self):
        if self.is_running:
            self.elapsed_time = time.time() - self.start_time
            self.is_running = False
            print("Timer paused.")

    def reset(self):
        self.start_time = None
        self.elapsed_time = 0
        self.is_running = False
        print("Timer reset.")

    def get_elapsed_time(self):
        if self.is_running:
            current_time = time.time()
            self.elapsed_time = current_time - self.start_time
        return self.elapsed_time

# example
def main():
    timer = Timer()
    timer.start()

    # main code

    total_elapsed_time = timer.get_elapsed_time()
    print(total_elapsed_time)
    print('Finish training')
