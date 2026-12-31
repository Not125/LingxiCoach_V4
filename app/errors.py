"""共享异常定义（不依赖 torch，避免为了一个异常类去加载 ultralytics）。"""


class PassCancelled(RuntimeError):
    """用户取消任务时抛出，由任务队列捕获并标记为 cancelled。"""
