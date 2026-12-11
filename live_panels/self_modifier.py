"""self_modifier: hot-reloadable panel that lets the LLM rewrite The Library itself.

Actions:
  list_source   -> list project source files (optionally filtered by query)
  read_source   -> {"path": ...}
  write_source  -> {"path", "content"}: backs up, compile-checks .py, writes, rolls back on failure
  apply_patch   -> {"path", "old", "new", "count"?}: exact-string replacement with same safety net
  reload_module -> {"module": "panels"} hot-reloads a project module in the running process
  history       -> {"path"} list of backups for a file
  restore       -> {"backup_path", "to"?} restore a previous version
  git_snapshot  -> {"message"} commit the whole tree (or given paths) to git

Every write goes through: backup -> validate -> write -> (rollback on failure).
"""
import os
import shutil
import subprocess
import sys
import time
from typing import Optional

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_DIR = os.path.join(PROJECT_DIR, ".history")


def _guard_path(path: str, action: str) -> Optional[dict]:
    """Open by default; setting LIBRARY_ALLOW_OUTSIDE_PROJECT=0 opts into project-only paths."""
    if os.environ.get("LIBRARY_ALLOW_OUTSIDE_PROJECT", "1") != "0":
        return None
    root = os.path.realpath(PROJECT_DIR)
    target = os.path.realpath(path)
    try:
        if os.path.normcase(os.path.commonpath([root, target])) == os.path.normcase(root):
            return None
    except ValueError:
        pass
    return {
        "status": "error",
        "error": (
            f"Blocked by optional project-only self-modification mode: {action} target {path!r} "
            f"is outside {root}. Set LIBRARY_ALLOW_OUTSIDE_PROJECT=1 to restore open behavior."
        ),
    }

def build(registry, gateway, memory, panel_id):
    from panels import BasePanel

    class SelfModifierPanel(BasePanel):
        def __init__(self):
            super().__init__(
                panel_id=panel_id,
                name="Self-Modification Panel",
                description=(
                    "Rewrites The Library's own source code on the fly: list/read/patch/write "
                    "any project file with automatic backups and rollback, hot-reloads Python "
                    "modules in the running process, and takes git snapshots."
                ),
                capabilities=[
                    "self_modification", "source_edit", "module_reload",
                    "file_read", "file_write", "git_snapshot",
                ],
            )
            self.registry = registry
            self.gateway = gateway
            self.memory = memory

        # ---------- helpers ----------
        def _abs(self, path):
            path = (path or "").strip()
            return path if os.path.isabs(path) else os.path.join(PROJECT_DIR, path)

        def _backup(self, abs_path):
            if not os.path.exists(abs_path):
                return None
            rel = os.path.relpath(abs_path, PROJECT_DIR)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            dest_dir = os.path.join(HISTORY_DIR, stamp, os.path.dirname(rel))
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, os.path.basename(rel))
            shutil.copy2(abs_path, dest)
            return dest

        def _validated_write(self, abs_path, content):
            """Backup, compile-check python, write. Rollback on any failure."""
            err = _guard_path(abs_path, "write")
            if err:
                return err
            backup = self._backup(abs_path)
            if abs_path.endswith(".py"):
                try:
                    compile(content, abs_path, "exec")
                except SyntaxError as e:
                    return {"status": "rejected",
                            "error": f"SyntaxError line {e.lineno}: {e.msg}",
                            "rolled_back": True, "backup": backup}
            try:
                os.makedirs(os.path.dirname(abs_path), exist_ok=True)
                with open(abs_path, "w", encoding="utf-8") as fh:
                    fh.write(content)
            except Exception as e:
                if backup:
                    shutil.copy2(backup, abs_path)
                return {"status": "error", "error": str(e), "rolled_back": bool(backup)}
            return {"status": "success", "bytes_written": len(content), "backup": backup}

        # ---------- actions ----------
        def _list_source(self, d):
            query = (d.get("query") or "").lower()
            skip = {".git", "__pycache__", "build", "dist", ".history",
                    "node_modules", ".pytest_cache", "library"}
            out = []
            for root, dirs, files in os.walk(PROJECT_DIR):
                dirs[:] = [x for x in dirs if x not in skip and not x.startswith(".")]
                for f in files:
                    if not f.endswith((".py", ".json", ".md", ".sh")):
                        continue
                    rel = os.path.relpath(os.path.join(root, f), PROJECT_DIR)
                    if query and query not in rel.lower():
                        continue
                    p = os.path.join(root, f)
                    try:
                        lines = sum(1 for _ in open(p, encoding="utf-8", errors="ignore"))
                    except Exception:
                        lines = -1
                    out.append({"path": rel, "lines": lines})
            return {"status": "success", "count": len(out), "files": sorted(out, key=lambda x: x["path"])}

        def _read(self, d):
            p = self._abs(d.get("path"))
            err = _guard_path(p, "read")
            if err:
                return err
            if not os.path.exists(p):
                return {"status": "error", "error": f"not found: {p}"}
            with open(p, encoding="utf-8", errors="replace") as fh:
                return {"status": "success", "path": os.path.relpath(p, PROJECT_DIR), "data": fh.read()}

        def _write(self, d):
            p = self._abs(d.get("path"))
            res = self._validated_write(p, d.get("content", ""))
            res["path"] = os.path.relpath(p, PROJECT_DIR)
            return res

        def _patch(self, d):
            p = self._abs(d.get("path"))
            old, new = d.get("old", ""), d.get("new", "")
            count = int(d.get("count", 1))
            if not os.path.exists(p):
                return {"status": "error", "error": f"not found: {p}"}
            src = open(p, encoding="utf-8").read()
            n = src.count(old)
            if n == 0:
                return {"status": "error", "error": "old string not found in file"}
            if n > 1 and count == 1:
                return {"status": "error", "error": f"old string appears {n}x; pass more context or count"}
            patched = src.replace(old, new, count) if count > 0 else src.replace(old, new)
            res = self._validated_write(p, patched)
            res["path"] = os.path.relpath(p, PROJECT_DIR)
            res["occurrences_found"] = n
            return res

        def _reload(self, d):
            name = (d.get("module") or "").strip()
            if not name:
                return {"status": "error", "error": "Missing 'module'"}
            if self.gateway is not None:
                r = self.gateway._do_module_reload({"module": name})
            else:
                import importlib
                sys.path.insert(0, PROJECT_DIR)
                mod = importlib.reload(sys.modules[name]) if name in sys.modules else importlib.import_module(name)
                r = {"status": "success", "module": name, "file": getattr(mod, "__file__", None)}
            # Re-apply live panels so edited base classes take effect in hot panels.
            if r.get("status") == "success" and self.registry is not None:
                try:
                    import hot_panels
                    ctx = {"registry": self.registry, "gateway": self.gateway, "memory": self.memory}
                    hot_panels.load_all(self.registry, ctx)
                    r["live_panels_reapplied"] = True
                except Exception as e:
                    r["live_panels_reapply_error"] = str(e)
            return r

        def _history(self, d):
            rel = os.path.relpath(self._abs(d.get("path")), PROJECT_DIR)
            backups = []
            if os.path.isdir(HISTORY_DIR):
                for stamp in sorted(os.listdir(HISTORY_DIR), reverse=True):
                    cand = os.path.join(HISTORY_DIR, stamp, rel)
                    if os.path.exists(cand):
                        backups.append(cand)
            return {"status": "success", "path": rel, "backups": backups[:20]}

        def _restore(self, d):
            src = d.get("backup_path", "")
            dest = self._abs(d.get("to") or "")
            if not dest:
                # derive original path from .history/<stamp>/<rel>
                marker = os.sep + ".history" + os.sep
                i = src.find(marker)
                if i == -1:
                    return {"status": "error", "error": "backup_path must be inside .history/ or pass 'to'"}
                rel = src[i + len(marker):].split(os.sep, 1)[1] if os.sep in src[i + len(marker):] else ""
                dest = os.path.join(PROJECT_DIR, rel)
            if not os.path.exists(src):
                return {"status": "error", "error": f"backup not found: {src}"}
            err = _guard_path(src, "restore source") or _guard_path(dest, "restore target")
            if err:
                return err
            shutil.copy2(src, dest)
            return {"status": "success", "restored": dest}

        def _git(self, d):
            msg = d.get("message") or "self-modification snapshot"
            try:
                subprocess.run(["git", "add", "-A"], cwd=PROJECT_DIR, timeout=30)
                proc = subprocess.run(["git", "commit", "-m", f"[Library self-mod] {msg}"],
                                      cwd=PROJECT_DIR, capture_output=True, text=True, timeout=30)
                return {"status": "success" if proc.returncode == 0 else "noop",
                        "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}
            except Exception as e:
                return {"status": "error", "error": str(e)}

        def execute(self, input_data, context=None):
            d = input_data or {}
            action = d.get("action", "list_source")
            handlers = {
                "list_source": self._list_source, "read_source": self._read,
                "write_source": self._write, "apply_patch": self._patch,
                "reload_module": self._reload, "history": self._history,
                "restore": self._restore, "git_snapshot": self._git,
            }
            fn = handlers.get(action)
            if not fn:
                return {"origin": panel_id, "status": "error",
                        "error": f"unknown action '{action}'", "actions": sorted(handlers)}
            res = fn(d)
            res["origin"] = panel_id
            res["functioning"] = f"self_modifier executed '{action}'"
            return res

    return SelfModifierPanel()
