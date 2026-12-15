"""Regression tests for managed director/worker isolation and native cron setup."""
import json
from pathlib import Path
import socket
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from coder_local_lb import Pool, Handler, NoAvailableReplica
from hermes_background_supervisor import NAME, provision


class AdmissionTests(unittest.TestCase):
    def test_worker_saturation_never_takes_director(self):
        replicas = [{"url": str(i)} for i in range(3)]
        pool = Pool(replicas, least_busy=True, max_per_backend=1,
                    reserve_director=True, wait_timeout=1)
        first = pool.next(lane="worker")
        second = pool.next(lane="worker")
        self.assertEqual({first["url"], second["url"]}, {"1", "2"})
        self.assertIs(pool.next(lane="director"), replicas[0])
        with self.assertRaisesRegex(NoAvailableReplica, "capacity wait"):
            pool.next(lane="worker")
        self.assertEqual(pool.inflight("0"), 1)
        pool.release(first)
        self.assertIs(pool.next(lane="worker"), first)
        for item in [first, second, replicas[0]]:
            pool.release(item)

    def test_waiter_cancellation_does_not_claim_slot(self):
        pool = Pool([{"url": "one"}], least_busy=True, max_per_backend=1, wait_timeout=3)
        first = pool.next()
        cancelled = threading.Event()
        outcome = []
        def wait():
            try:
                pool.next(cancelled=cancelled.is_set)
            except NoAvailableReplica as exc:
                outcome.append(str(exc))
        t = threading.Thread(target=wait)
        t.start()
        cancelled.set()
        t.join(2)
        self.assertFalse(t.is_alive())
        self.assertIn("disconnected", outcome[0])
        self.assertEqual(pool.inflight("one"), 1)
        pool.release(first)
        self.assertIs(pool.next(), first)
        pool.release(first)

    def test_retired_worker_never_falls_back_to_director(self):
        a, b = {"url": "a"}, {"url": "b"}
        pool = Pool([a, b], least_busy=True, reserve_director=True, max_per_backend=1)
        pool.set_available("b", False)
        self.assertEqual(pool.available_count("worker"), 0)
        with self.assertRaises(NoAvailableReplica):
            pool.next(lane="worker")
        self.assertIs(pool.next(lane="director"), a)
        pool.release(a)


class DisconnectTests(unittest.TestCase):
    def test_disconnect_during_header_wait_releases_replica(self):
        entered = threading.Event()
        disconnected = threading.Event()
        class Backend(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                entered.set()
                self.connection.settimeout(5)
                try:
                    if not self.connection.recv(1):
                        disconnected.set()
                except ConnectionResetError:
                    disconnected.set()
            def log_message(self, *args):
                pass
        backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        proxy = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        proxy.verbose = False
        url = f"http://127.0.0.1:{backend.server_port}"
        proxy.pool = Pool([{"url": url}], least_busy=True, max_per_backend=1, wait_timeout=3)
        servers = [backend, proxy]
        for srv in servers:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
        client = socket.create_connection(("127.0.0.1", proxy.server_port), timeout=3)
        self.addCleanup(client.close)
        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
        self.assertTrue(entered.wait(3))
        self.assertEqual(proxy.pool.inflight(url), 1)
        client.shutdown(socket.SHUT_RDWR)
        client.close()
        self.assertTrue(disconnected.wait(3), "upstream did not observe client disconnect")
        deadline = time.monotonic() + 3
        while proxy.pool.inflight(url) and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertEqual(proxy.pool.inflight(url), 0)
        self.assertEqual(proxy.pool.stats()["client_cancellations"], 1)
        self.assertEqual(proxy.pool.stats()["max_per_backend"], 1)

    def test_http_worker_lane_routes_only_to_worker(self):
        class Backend(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.assert_path = self.path
                body = json.dumps({"port": self.server.server_port, "path": self.path}).encode()
                self.send_response(200)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *args):
                pass
        director = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        worker = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        proxy = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        proxy.verbose = False
        proxy.pool = Pool([{"url": f"http://127.0.0.1:{s.server_port}"} for s in (director, worker)],
                          least_busy=True, max_per_backend=1, reserve_director=True)
        for srv in (director, worker, proxy):
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
        for prefix, backend in (("", director), ("/worker", worker)):
            with urlopen(Request(f"http://127.0.0.1:{proxy.server_port}{prefix}/v1/chat/completions",
                                 data=b"{}", method="POST"), timeout=3) as response:
                self.assertEqual(json.load(response), {"port": backend.server_port,
                                                      "path": "/v1/chat/completions"})


class SupervisorTests(unittest.TestCase):
    def options(self):
        return dict(workspace=Path("/project"), model="local", base_url="http://127.0.0.1:80/worker/v1")

    def test_background_job_local_only_and_on_worker_lane(self):
        listing = Mock(return_value=[])
        create = Mock(return_value={"id": "job"})
        self.assertEqual(provision(listing, create, **self.options())["status"], "created")
        args = create.call_args.kwargs
        self.assertEqual(args["deliver"], "local")
        self.assertFalse(args["attach_to_session"])
        self.assertIsNone(args["repeat"])
        self.assertEqual(args["base_url"], self.options()["base_url"])

    def test_existing_jobs_are_not_duplicated_or_resumed(self):
        create = Mock()
        for jobs, result in [
            ([{"id": "operator", "enabled": True}], "operator-cron-present"),
            ([{"id": "managed", "name": NAME, "enabled": False, "workdir": "/project",
               "base_url": self.options()["base_url"]}], "existing"),
            ([{"id": "managed", "name": NAME, "base_url": "old"}], "existing-route-needs-review")
        ]:
            self.assertEqual(provision(Mock(return_value=jobs), create, **self.options())["status"], result)
        create.assert_not_called()

if __name__ == "__main__":
    unittest.main()
