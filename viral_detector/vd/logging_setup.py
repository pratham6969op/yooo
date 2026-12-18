"""Structured logging: readable on the console, JSON-lines in the log file."""
import json
import logging


class JsonFormatter(logging.Formatter):
    def format(self, record):
        out = {"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
               "level": record.levelname, "event": record.getMessage()}
        out.update(getattr(record, "data", {}))
        return json.dumps(out, default=str)


class ConsoleFormatter(logging.Formatter):
    def format(self, record):
        data = getattr(record, "data", {})
        extra = " ".join(f"{k}={v}" for k, v in data.items())
        return f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<7} {record.getMessage()} {extra}"


def setup_logging(log_file, level=logging.INFO):
    root = logging.getLogger("vd")
    root.setLevel(level)
    root.handlers.clear()
    console = logging.StreamHandler()
    console.setFormatter(ConsoleFormatter())
    fileh = logging.FileHandler(log_file, encoding="utf-8")
    fileh.setFormatter(JsonFormatter())
    root.addHandler(console)
    root.addHandler(fileh)
    return root
