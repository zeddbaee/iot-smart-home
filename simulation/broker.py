"""Broker mini 'Kafka-like': topic = log append-only, consumer group punya offset sendiri.
API sengaja mirip Kafka (send / poll / commit) supaya mudah diganti kafka-python / confluent-kafka."""
import json, threading
from collections import defaultdict
from dataclasses import dataclass

@dataclass
class Message:
    topic: str
    offset: int
    key: str
    value: dict

class Broker:
    def __init__(self, persist_path=None):
        self.logs = defaultdict(list)          # topic -> [Message]
        self.offsets = defaultdict(int)        # (group, topic) -> next offset
        self.lock = threading.Lock()
        self.persist = open(persist_path, "w", encoding="utf-8") if persist_path else None

    def send(self, topic, value, key=None):
        with self.lock:
            m = Message(topic, len(self.logs[topic]), key, value)
            self.logs[topic].append(m)
            if self.persist:                   # durability ala commit-log Kafka
                self.persist.write(json.dumps({"topic": topic, "offset": m.offset, "key": key, "value": value}) + "\n")
        return m

    def poll(self, group, topics, max_records=1000):
        out = []
        with self.lock:
            for t in topics:
                start = self.offsets[(group, t)]
                out += self.logs[t][start:start + max_records]
        return out

    def commit(self, group, msgs):
        with self.lock:
            for m in msgs:
                self.offsets[(group, m.topic)] = max(self.offsets[(group, m.topic)], m.offset + 1)

    def lag(self, group):
        return {t: len(l) - self.offsets[(group, t)] for t, l in self.logs.items()}

    def stats(self):
        return {t: len(l) for t, l in self.logs.items()}

class Producer:
    def __init__(self, broker): self.b = broker
    def send(self, topic, value, key=None): return self.b.send(topic, value, key)

class Consumer:
    def __init__(self, broker, group, topics): self.b, self.group, self.topics = broker, group, topics
    def poll(self, max_records=1000): return self.b.poll(self.group, self.topics, max_records)
    def commit(self, msgs): self.b.commit(self.group, msgs)
