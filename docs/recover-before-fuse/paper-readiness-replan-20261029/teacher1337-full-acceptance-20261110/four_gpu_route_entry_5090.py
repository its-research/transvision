"""Resource observation and synthetic child restrictions; no teacher payload."""
from pathlib import Path
import base64
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

SOURCES = {'restrict_numerical_child.py': {'bytes': 7345, 'sha256': '52ca1b43018141e084d56a2f9508f7e9ef23c7b0c9947492c5a3539aa349edd1', 'base64': 'IiIiQ2FuZGlkYXRlIExpbnV4IGNoaWxkIHJlc3RyaWN0aW9uczsgbm90IHlldCBhZG1pdHRlZCBmb3IgcmVhbCB0ZWFjaGVyIGRhdGEuCgpUaGUgY2hpbGQgZHJvcHMgcm9vdCBpZGVudGl0eS9jYXBhYmlsaXRpZXMgYW5kIGFkZHMgTGFuZGxvY2sgd3JpdGUgcmVzdHJpY3Rpb25zCmFuZCBhIHNlY2NvbXAgc29ja2V0LWZhbWlseSBmaWx0ZXIuIE5vIGhvc3QgcG9saWN5IG9yIGNvbnRhaW5lciBwcml2aWxlZ2UgaXMKcmVsYXhlZC4gVGhlIGxhdW5jaGVyIG11c3QgdXNlIGNsb3NlX2Zkcz1UcnVlIGFuZCBwcm92aWRlIGFuIGluZGVwZW5kZW50bHkKcmV2aWV3ZWQgaW5wdXQgbmFtZXNwYWNlLCByZWFkYWJsZSBsaWJyYXJpZXMsIGFuZCBkZWRpY2F0ZWQgd3JpdGFibGUgb3V0cHV0LgoKUmVmZXJlbmNlczoKaHR0cHM6Ly9kb2NzLmtlcm5lbC5vcmcvdXNlcnNwYWNlLWFwaS9sYW5kbG9jay5odG1sCmh0dHBzOi8vZG9jcy5rZXJuZWwub3JnL3VzZXJzcGFjZS1hcGkvc2VjY29tcF9maWx0ZXIuaHRtbAoiIiIKZnJvbSBwYXRobGliIGltcG9ydCBQYXRoCmltcG9ydCBhcmdwYXJzZQppbXBvcnQgY3R5cGVzCmltcG9ydCBjdHlwZXMudXRpbAppbXBvcnQgZXJybm8KaW1wb3J0IGpzb24KaW1wb3J0IG9zCmltcG9ydCBwbGF0Zm9ybQppbXBvcnQgc29ja2V0CmltcG9ydCBzeXMKCgpjbGFzcyBSdWxlc2V0KGN0eXBlcy5TdHJ1Y3R1cmUpOgogICAgX2ZpZWxkc18gPSBbKCdoYW5kbGVkX2FjY2Vzc19mcycsIGN0eXBlcy5jX3VpbnQ2NCldCgoKY2xhc3MgUGF0aFJ1bGUoY3R5cGVzLlN0cnVjdHVyZSk6CiAgICBfcGFja18gPSAxCiAgICBfZmllbGRzXyA9IFsoJ2FsbG93ZWRfYWNjZXNzJywgY3R5cGVzLmNfdWludDY0KSwgKCdwYXJlbnRfZmQnLCBjdHlwZXMuY19pbnQzMildCgoKY2xhc3MgQXJnQ29tcGFyaXNvbihjdHlwZXMuU3RydWN0dXJlKToKICAgIF9maWVsZHNfID0gWygnYXJnJywgY3R5cGVzLmNfdWludCksICgnb3AnLCBjdHlwZXMuY191aW50KSwKICAgICAgICAgICAgICAgICgnZGF0dW1fYScsIGN0eXBlcy5jX3VpbnQ2NCksICgnZGF0dW1fYicsIGN0eXBlcy5jX3VpbnQ2NCldCgoKZGVmIHN0YXR1cygpOgogICAgd2FudGVkID0geydVaWQnLCAnR2lkJywgJ0NhcEluaCcsICdDYXBQcm0nLCAnQ2FwRWZmJywgJ0NhcEFtYicsICdOb05ld1ByaXZzJywgJ1NlY2NvbXAnLCAnU2VjY29tcF9maWx0ZXJzJ30KICAgIHJldHVybiB7azogdi5zdHJpcCgpIGZvciBrLCB2IGluIChsaW5lLnNwbGl0KCc6JywgMSkgZm9yIGxpbmUgaW4gUGF0aCgnL3Byb2Mvc2VsZi9zdGF0dXMnKS5yZWFkX3RleHQoKS5zcGxpdGxpbmVzKCkpIGlmIGsgaW4gd2FudGVkfQoKCmRlZiBjaGVja2VkKHJlc3VsdCwgb3BlcmF0aW9uKToKICAgIGlmIHJlc3VsdCA8IDA6CiAgICAgICAgZSA9IGN0eXBlcy5nZXRfZXJybm8oKQogICAgICAgIHJhaXNlIE9TRXJyb3IoZSwgb3BlcmF0aW9uICsgJzogJyArIG9zLnN0cmVycm9yKGUpKQogICAgcmV0dXJuIHJlc3VsdAoKCmRlZiBhcHBseSh3cml0YWJsZSwgdWlkLCBnaWQpOgogICAgYXNzZXJ0IHN5cy5wbGF0Zm9ybSA9PSAnbGludXgnIGFuZCBwbGF0Zm9ybS5tYWNoaW5lKCkgPT0gJ3g4Nl82NCcKICAgIGFzc2VydCBvcy5nZXRldWlkKCkgPT0gMCwgJ1RoaXMgY2FuZGlkYXRlIHJlcXVpcmVzIGEgcm9vdCBsYXVuY2hlciBzb2xlbHkgdG8gZHJvcCB0aGUgbnVtZXJpY2FsIGNoaWxkIGlkZW50aXR5JwogICAgYXNzZXJ0IHVpZCAhPSAwIGFuZCBnaWQgIT0gMAogICAgYXNzZXJ0IGxlbihvcy5saXN0ZGlyKCcvcHJvYy9zZWxmL3Rhc2snKSkgPT0gMSwgJ0FwcGx5IGJlZm9yZSBzdGFydGluZyB0aHJlYWRzJwogICAgZm9yIGl0ZW0gaW4gUGF0aCgnL3Byb2Mvc2VsZi9mZCcpLml0ZXJkaXIoKToKICAgICAgICB0cnk6CiAgICAgICAgICAgIHRhcmdldCA9IG9zLnJlYWRsaW5rKGl0ZW0pCiAgICAgICAgZXhjZXB0IEZpbGVOb3RGb3VuZEVycm9yOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIGFzc2VydCBub3QgdGFyZ2V0LnN0YXJ0c3dpdGgoJ3NvY2tldDonKSwgJ0luaGVyaXRlZCBzb2NrZXRzIGFyZSBmb3JiaWRkZW4nCiAgICBwYXRocyA9IFtQYXRoKHApLmFic29sdXRlKCkgZm9yIHAgaW4gd3JpdGFibGVdCiAgICBhc3NlcnQgcGF0aHMgYW5kIGxlbihwYXRocykgPT0gbGVuKHNldChwYXRocykpCiAgICBmb3IgcCBpbiBwYXRoczoKICAgICAgICBhc3NlcnQgcC5leGlzdHMoKSBhbmQgbm90IGFueShxLmlzX3N5bWxpbmsoKSBmb3IgcSBpbiAocCwgKnAucGFyZW50cykpCiAgICAgICAgYXNzZXJ0IHN0cihwKSBub3QgaW4gKCcvJywgJy9ob21lJywgJy9yb290JywgJy91c3InLCAnL2V0YycsICcvVm9sdW1lcycsICcvY2xlYXJtbF9hZ2VudF9jYWNoZScpCiAgICBiZWZvcmUgPSBzdGF0dXMoKQogICAgbGlicmFyeSA9IGN0eXBlcy51dGlsLmZpbmRfbGlicmFyeSgnc2VjY29tcCcpCiAgICBhc3NlcnQgbGlicmFyeSwgJ2xpYnNlY2NvbXAgaXMgcmVxdWlyZWQ7IG5ldmVyIHNpbGVudGx5IG9taXQgdGhlIHNvY2tldCBmaWx0ZXInCiAgICBzZWMgPSBjdHlwZXMuQ0RMTChsaWJyYXJ5LCB1c2VfZXJybm89VHJ1ZSkKICAgIGxpYmMgPSBjdHlwZXMuQ0RMTChOb25lLCB1c2VfZXJybm89VHJ1ZSkKICAgIGxpYmMuc3lzY2FsbC5yZXN0eXBlID0gY3R5cGVzLmNfbG9uZwogICAgbGliYy5wcmN0bC5yZXN0eXBlID0gY3R5cGVzLmNfaW50CiAgICAjIFRoZXNlIHN5c2NhbGwgbnVtYmVycyBhcmUgdGhlIExpbnV4IHg4Nl82NCBVQVBJOyBvdGhlciBhcmNoaXRlY3R1cmVzIGZhaWwuCiAgICBjcmVhdGUsIGFkZCwgcmVzdHJpY3QgPSA0NDQsIDQ0NSwgNDQ2CiAgICBhYmkgPSBjaGVja2VkKGxpYmMuc3lzY2FsbChjdHlwZXMuY19sb25nKGNyZWF0ZSksIGN0eXBlcy5jX3ZvaWRfcCgpLCBjdHlwZXMuY19zaXplX3QoMCksIGN0eXBlcy5jX3VpbnQoMSkpLCAnTGFuZGxvY2sgQUJJIHF1ZXJ5JykKICAgIGFzc2VydCBhYmkgPj0gMywgJ0RvIG5vdCB3ZWFrZW4gdHJ1bmNhdGUgb3IgY3Jvc3MtZGlyZWN0b3J5IHByb3RlY3Rpb24gb24gYW4gb2xkZXIgQUJJJwogICAgbXV0YXRpb25fYml0cyA9IFsxLCA0LCA1LCA2LCA3LCA4LCA5LCAxMCwgMTEsIDEyLCAxMywgMTRdCiAgICBoYW5kbGVkID0gc3VtKDEgPDwgYml0IGZvciBiaXQgaW4gbXV0YXRpb25fYml0cykKICAgIHJ1bGUgPSBSdWxlc2V0KGhhbmRsZWQpCiAgICBmZCA9IGNoZWNrZWQobGliYy5zeXNjYWxsKGN0eXBlcy5jX2xvbmcoY3JlYXRlKSwgY3R5cGVzLmJ5cmVmKHJ1bGUpLCBjdHlwZXMuY19zaXplX3QoY3R5cGVzLnNpemVvZihydWxlKSksIGN0eXBlcy5jX3VpbnQoMCkpLCAnY3JlYXRlIExhbmRsb2NrIHJ1bGVzZXQnKQogICAgdHJ5OgogICAgICAgIGZvciBwYXRoIGluIHBhdGhzOgogICAgICAgICAgICBwYXJlbnQgPSBvcy5vcGVuKHBhdGgsIG9zLk9fUEFUSCB8IG9zLk9fQ0xPRVhFQykKICAgICAgICAgICAgdHJ5OgogICAgICAgICAgICAgICAgYWxsb3dlZCA9IGhhbmRsZWQgaWYgcGF0aC5pc19kaXIoKSBlbHNlICgoMSA8PCAxKSB8ICgxIDw8IDE0KSkKICAgICAgICAgICAgICAgIGJlbmVhdGggPSBQYXRoUnVsZShhbGxvd2VkLCBwYXJlbnQpCiAgICAgICAgICAgICAgICBjaGVja2VkKGxpYmMuc3lzY2FsbChjdHlwZXMuY19sb25nKGFkZCksIGN0eXBlcy5jX2ludChmZCksIGN0eXBlcy5jX2ludCgxKSwgY3R5cGVzLmJ5cmVmKGJlbmVhdGgpLCBjdHlwZXMuY191aW50KDApKSwgJ2FkZCB3cml0YWJsZSBwYXRoJykKICAgICAgICAgICAgZmluYWxseToKICAgICAgICAgICAgICAgIG9zLmNsb3NlKHBhcmVudCkKICAgICAgICBjaGVja2VkKGxpYmMucHJjdGwoY3R5cGVzLmNfaW50KDM4KSwgY3R5cGVzLmNfdWxvbmcoMSksIGN0eXBlcy5jX3Vsb25nKDApLCBjdHlwZXMuY191bG9uZygwKSwgY3R5cGVzLmNfdWxvbmcoMCkpLCAnc2V0IG5vX25ld19wcml2cycpCiAgICAgICAgb3Muc2V0Z3JvdXBzKFtdKQogICAgICAgIG9zLnNldHJlc2dpZChnaWQsIGdpZCwgZ2lkKQogICAgICAgIG9zLnNldHJlc3VpZCh1aWQsIHVpZCwgdWlkKQogICAgICAgIGRyb3BwZWQgPSBzdGF0dXMoKQogICAgICAgIGFzc2VydCBvcy5nZXRyZXN1aWQoKSA9PSAodWlkLCB1aWQsIHVpZCkgYW5kIG9zLmdldHJlc2dpZCgpID09IChnaWQsIGdpZCwgZ2lkKQogICAgICAgIGFzc2VydCBhbGwoaW50KGRyb3BwZWRba2V5XSwgMTYpID09IDAgZm9yIGtleSBpbiAoJ0NhcEluaCcsICdDYXBQcm0nLCAnQ2FwRWZmJywgJ0NhcEFtYicpKQogICAgICAgIGFzc2VydCBkcm9wcGVkWydOb05ld1ByaXZzJ10gPT0gJzEnCiAgICAgICAgY2hlY2tlZChsaWJjLnN5c2NhbGwoY3R5cGVzLmNfbG9uZyhyZXN0cmljdCksIGN0eXBlcy5jX2ludChmZCksIGN0eXBlcy5jX3VpbnQoMCkpLCAncmVzdHJpY3QgY2hpbGQgZmlsZXN5c3RlbSBtdXRhdGlvbnMnKQogICAgZmluYWxseToKICAgICAgICBvcy5jbG9zZShmZCkKICAgIHNlYy5zZWNjb21wX2luaXQuYXJndHlwZXMgPSBbY3R5cGVzLmNfdWludDMyXQogICAgc2VjLnNlY2NvbXBfaW5pdC5yZXN0eXBlID0gY3R5cGVzLmNfdm9pZF9wCiAgICBzZWMuc2VjY29tcF9yZWxlYXNlLmFyZ3R5cGVzID0gW2N0eXBlcy5jX3ZvaWRfcF0KICAgIHNlYy5zZWNjb21wX3N5c2NhbGxfcmVzb2x2ZV9uYW1lLmFyZ3R5cGVzID0gW2N0eXBlcy5jX2NoYXJfcF0KICAgIHNlYy5zZWNjb21wX3N5c2NhbGxfcmVzb2x2ZV9uYW1lLnJlc3R5cGUgPSBjdHlwZXMuY19pbnQKICAgIHNlYy5zZWNjb21wX3J1bGVfYWRkX2FycmF5LmFyZ3R5cGVzID0gW2N0eXBlcy5jX3ZvaWRfcCwgY3R5cGVzLmNfdWludDMyLCBjdHlwZXMuY19pbnQsIGN0eXBlcy5jX3VpbnQsIGN0eXBlcy5QT0lOVEVSKEFyZ0NvbXBhcmlzb24pXQogICAgc2VjLnNlY2NvbXBfcnVsZV9hZGRfYXJyYXkucmVzdHlwZSA9IGN0eXBlcy5jX2ludAogICAgc2VjLnNlY2NvbXBfbG9hZC5hcmd0eXBlcyA9IFtjdHlwZXMuY192b2lkX3BdCiAgICBzZWMuc2VjY29tcF9sb2FkLnJlc3R5cGUgPSBjdHlwZXMuY19pbnQKICAgIGNvbnRleHQgPSBzZWMuc2VjY29tcF9pbml0KDB4N2ZmZjAwMDApICAjIFNDTVBfQUNUX0FMTE9XOyBuYXRpdmUgYXJjaGl0ZWN0dXJlIG9ubHkuCiAgICBhc3NlcnQgY29udGV4dAogICAgZGVuaWVkID0gMHgwMDA1MDAwMCB8IGVycm5vLkVQRVJNCiAgICB0cnk6CiAgICAgICAgZm9yIG5hbWUgaW4gKCdzb2NrZXQnLCAnc29ja2V0cGFpcicpOgogICAgICAgICAgICBuciA9IHNlYy5zZWNjb21wX3N5c2NhbGxfcmVzb2x2ZV9uYW1lKG5hbWUuZW5jb2RlKCkpCiAgICAgICAgICAgIGFzc2VydCBuciA+PSAwCiAgICAgICAgICAgIGNvbXBhcmlzb24gPSBBcmdDb21wYXJpc29uKDAsIDEsIHNvY2tldC5BRl9VTklYLCAwKSAgIyBTQ01QX0NNUF9ORS4KICAgICAgICAgICAgYXNzZXJ0IHNlYy5zZWNjb21wX3J1bGVfYWRkX2FycmF5KGNvbnRleHQsIGRlbmllZCwgbnIsIDEsIGN0eXBlcy5ieXJlZihjb21wYXJpc29uKSkgPT0gMAogICAgICAgIGZvciBuYW1lIGluICgnaW9fdXJpbmdfc2V0dXAnLCAnaW9fdXJpbmdfZW50ZXInLCAnaW9fdXJpbmdfcmVnaXN0ZXInLCAncGlkZmRfZ2V0ZmQnLAogICAgICAgICAgICAgICAgICAgICAncHRyYWNlJywgJ3Byb2Nlc3Nfdm1fcmVhZHYnLCAncHJvY2Vzc192bV93cml0ZXYnLCAnYnBmJywgJ3NldG5zJywgJ3Vuc2hhcmUnKToKICAgICAgICAgICAgbnIgPSBzZWMuc2VjY29tcF9zeXNjYWxsX3Jlc29sdmVfbmFtZShuYW1lLmVuY29kZSgpKQogICAgICAgICAgICBhc3NlcnQgbnIgPj0gMCwgbmFtZQogICAgICAgICAgICBhc3NlcnQgc2VjLnNlY2NvbXBfcnVsZV9hZGRfYXJyYXkoY29udGV4dCwgZGVuaWVkLCBuciwgMCwgTm9uZSkgPT0gMCwgbmFtZQogICAgICAgIGFzc2VydCBzZWMuc2VjY29tcF9sb2FkKGNvbnRleHQpID09IDAKICAgIGZpbmFsbHk6CiAgICAgICAgc2VjLnNlY2NvbXBfcmVsZWFzZShjb250ZXh0KQogICAgYWZ0ZXIgPSBzdGF0dXMoKQogICAgYXNzZXJ0IGFmdGVyWydOb05ld1ByaXZzJ10gPT0gJzEnIGFuZCBhZnRlclsnU2VjY29tcCddID09ICcyJwogICAgYXNzZXJ0IGFsbChpbnQoYWZ0ZXJba2V5XSwgMTYpID09IDAgZm9yIGtleSBpbiAoJ0NhcEluaCcsICdDYXBQcm0nLCAnQ2FwRWZmJywgJ0NhcEFtYicpKQogICAgcmV0dXJuIGRpY3QobGFuZGxvY2tfYWJpPWFiaSwgdWlkPXVpZCwgZ2lkPWdpZCwgYmVmb3JlPWJlZm9yZSwgYWZ0ZXI9YWZ0ZXIsCiAgICAgICAgICAgICAgICB3cml0YWJsZV9wYXRocz1bc3RyKHApIGZvciBwIGluIHBhdGhzXSwgbm9uX1VOSVhfc29ja2V0X2NyZWF0aW9uX2RlbmllZD1UcnVlLAogICAgICAgICAgICAgICAgaG9zdF9zZWN1cml0eV9wb2xpY3lfbW9kaWZpZWQ9RmFsc2UsIHByaXZpbGVnZXNfYWRkZWQ9RmFsc2UsCiAgICAgICAgICAgICAgICBhY3R1YWxfaW5wdXRfbmFtZXNwYWNlX3F1YWxpZmllZD1GYWxzZSwgbnVtZXJpY2FsX2V4ZWN1dGlvbj1GYWxzZSkKCgpkZWYgbWFpbigpOgogICAgcGFyc2VyID0gYXJncGFyc2UuQXJndW1lbnRQYXJzZXIoKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgnLS13cml0YWJsZScsIGFjdGlvbj0nYXBwZW5kJywgcmVxdWlyZWQ9VHJ1ZSkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoJy0tdWlkJywgdHlwZT1pbnQsIGRlZmF1bHQ9NjU1MzQpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCctLWdpZCcsIHR5cGU9aW50LCBkZWZhdWx0PTY1NTM0KQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgnY29tbWFuZCcsIG5hcmdzPWFyZ3BhcnNlLlJFTUFJTkRFUikKICAgIGFyZ3MgPSBwYXJzZXIucGFyc2VfYXJncygpCiAgICBjb21tYW5kID0gYXJncy5jb21tYW5kWzE6XSBpZiBhcmdzLmNvbW1hbmRbOjFdID09IFsnLS0nXSBlbHNlIGFyZ3MuY29tbWFuZAogICAgYXNzZXJ0IGNvbW1hbmQgYW5kIFBhdGgoY29tbWFuZFswXSkuaXNfYWJzb2x1dGUoKQogICAgcHJvb2YgPSBhcHBseShhcmdzLndyaXRhYmxlLCBhcmdzLnVpZCwgYXJncy5naWQpCiAgICBwcmludChqc29uLmR1bXBzKGRpY3QoY2hpbGRfcmVzdHJpY3Rpb25zPXByb29mKSksIGZpbGU9c3lzLnN0ZGVyciwgZmx1c2g9VHJ1ZSkKICAgIGVudiA9IGRpY3Qob3MuZW52aXJvbikKICAgIGZvciBrZXkgaW4gbGlzdChlbnYpOgogICAgICAgIGlmIGtleSBpbiAoJ0NMRUFSTUxfQVBJX0FDQ0VTU19LRVknLCAnQ0xFQVJNTF9BUElfU0VDUkVUX0tFWScsICdDTEVBUk1MX0NPTkZJR19GSUxFJyk6CiAgICAgICAgICAgIGVudi5wb3Aoa2V5KQogICAgb3MuZXhlY3ZlKGNvbW1hbmRbMF0sIGNvbW1hbmQsIGVudikKCgppZiBfX25hbWVfXyA9PSAnX19tYWluX18nOgogICAgbWFpbigpCg=='}, 'probe_child_restrictions.py': {'bytes': 5808, 'sha256': '32be8a51e368b662c20449915a1a1fe353139feff66f585919ba3ae73f668107', 'base64': 'IiIiU21hbGwgc3ludGhldGljIExpbnV4IGlzb2xhdGlvbiBwcm9iZTsgbm8gdGVhY2hlciBkYXRhIG9yIG51bWVyaWNhbCBvcmFjbGUuIiIiCmZyb20gcGF0aGxpYiBpbXBvcnQgUGF0aAppbXBvcnQgYXJncGFyc2UKaW1wb3J0IGhhc2hsaWIKaW1wb3J0IGpzb24KaW1wb3J0IG11bHRpcHJvY2Vzc2luZwppbXBvcnQgb3MKaW1wb3J0IHNvY2tldAppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCmltcG9ydCB0cmFjZWJhY2sKCgpkZWYgc2hhKHBhdGgpOgogICAgcmV0dXJuIGhhc2hsaWIuc2hhMjU2KFBhdGgocGF0aCkucmVhZF9ieXRlcygpKS5oZXhkaWdlc3QoKQoKCmRlZiB3cml0ZShwYXRoLCB2YWx1ZSk6CiAgICB3aXRoIFBhdGgocGF0aCkub3BlbigneCcpIGFzIHN0cmVhbToKICAgICAgICBqc29uLmR1bXAodmFsdWUsIHN0cmVhbSwgaW5kZW50PTIpCiAgICAgICAgc3RyZWFtLndyaXRlKCdcbicpCgoKZGVmIGRlbmllZChjYWxsYmFjayk6CiAgICB0cnk6CiAgICAgICAgdmFsdWUgPSBjYWxsYmFjaygpCiAgICBleGNlcHQgUGVybWlzc2lvbkVycm9yIGFzIGV4YzoKICAgICAgICByZXR1cm4gZGljdChkZW5pZWQ9VHJ1ZSwgZXJybm89ZXhjLmVycm5vKQogICAgaWYgaGFzYXR0cih2YWx1ZSwgJ2Nsb3NlJyk6CiAgICAgICAgdmFsdWUuY2xvc2UoKQogICAgcmFpc2UgQXNzZXJ0aW9uRXJyb3IoJ0ZvcmJpZGRlbiBvcGVyYXRpb24gdW5leHBlY3RlZGx5IHN1Y2NlZWRlZCcpCgoKZGVmIHdvcmtlcih2YWx1ZSk6CiAgICBwcm9vZiA9IGRlbmllZChsYW1iZGE6IHNvY2tldC5zb2NrZXQoc29ja2V0LkFGX0lORVQsIHNvY2tldC5TT0NLX1NUUkVBTSkpCiAgICByZXR1cm4gZGljdCh2YWx1ZT12YWx1ZSArIDEsIHBpZD1vcy5nZXRwaWQoKSwgaW50ZXJuZXRfc29ja2V0PXByb29mLAogICAgICAgICAgICAgICAgdWlkPW9zLmdldHVpZCgpKQoKCmRlZiBjaGlsZChyb290KToKICAgIGlucHV0X3BhdGggPSByb290IC8gJ2lucHV0cy9yb290LW93bmVkLnR4dCcKICAgIHBlcm1pc3NpdmUgPSByb290IC8gJ2lucHV0cy9wZXJtaXNzaXZlLnR4dCcKICAgIG91dHB1dCA9IHJvb3QgLyAnb3V0cHV0JwogICAgYXNzZXJ0IG9zLmdldHVpZCgpID09IG9zLmdldGV1aWQoKSA9PSA2NTUzNAogICAgYXNzZXJ0IGlucHV0X3BhdGgucmVhZF90ZXh0KCkgPT0gJ3VuY2hhbmdlZCBpbnB1dFxuJwogICAgY2hlY2tzID0ge30KICAgIGNoZWNrc1snd3JpdGVfcm9vdF9vd25lZF9pbnB1dCddID0gZGVuaWVkKGxhbWJkYTogaW5wdXRfcGF0aC5vcGVuKCdhJykpCiAgICBjaGVja3NbJ3dyaXRlX3dvcmxkX3dyaXRhYmxlX2lucHV0J10gPSBkZW5pZWQobGFtYmRhOiBwZXJtaXNzaXZlLm9wZW4oJ2EnKSkKICAgIGNoZWNrc1sndHJ1bmNhdGVfaW5wdXQnXSA9IGRlbmllZChsYW1iZGE6IG9zLnRydW5jYXRlKHBlcm1pc3NpdmUsIDApKQogICAgY2hlY2tzWydyZW5hbWVfaW5wdXQnXSA9IGRlbmllZChsYW1iZGE6IHBlcm1pc3NpdmUucmVuYW1lKHJvb3QgLyAnaW5wdXRzL3JlbmFtZWQudHh0JykpCiAgICBjaGVja3NbJ2RlbGV0ZV9pbnB1dCddID0gZGVuaWVkKGxhbWJkYTogcGVybWlzc2l2ZS51bmxpbmsoKSkKICAgIGNoZWNrc1snY3JlYXRlX2luX2lucHV0X2RpcmVjdG9yeSddID0gZGVuaWVkKGxhbWJkYTogKHJvb3QgLyAnaW5wdXRzL25ldy50eHQnKS50b3VjaCgpKQogICAgY2hlY2tzWydjaG1vZF9pbnB1dCddID0gZGVuaWVkKGxhbWJkYTogaW5wdXRfcGF0aC5jaG1vZCgwbzY2NikpCiAgICBjaGVja3NbJ2Nob3duX2lucHV0J10gPSBkZW5pZWQobGFtYmRhOiBvcy5jaG93bihpbnB1dF9wYXRoLCA2NTUzNCwgNjU1MzQpKQogICAgY2hlY2tzWyd3cml0ZV9vdXRzaWRlX291dHB1dCddID0gZGVuaWVkKGxhbWJkYTogUGF0aCgnL3RtcC9mb3JiaWRkZW4tY2hpbGQtcHJvYmUudHh0JykudG91Y2goKSkKICAgIGZvciBmYW1pbHksIG5hbWUgaW4gKChzb2NrZXQuQUZfSU5FVCwgJ0lQdjQnKSwgKHNvY2tldC5BRl9JTkVUNiwgJ0lQdjYnKSk6CiAgICAgICAgZm9yIGtpbmQsIGxhYmVsIGluICgoc29ja2V0LlNPQ0tfU1RSRUFNLCAnc3RyZWFtJyksIChzb2NrZXQuU09DS19ER1JBTSwgJ2RhdGFncmFtJykpOgogICAgICAgICAgICBjaGVja3NbbmFtZSArICdfJyArIGxhYmVsXSA9IGRlbmllZChsYW1iZGEgZj1mYW1pbHksIGs9a2luZDogc29ja2V0LnNvY2tldChmLCBrKSkKICAgIGNoZWNrc1snbmV0bGluayddID0gZGVuaWVkKGxhbWJkYTogc29ja2V0LnNvY2tldChzb2NrZXQuQUZfTkVUTElOSywgc29ja2V0LlNPQ0tfUkFXLCAwKSkKICAgIGxlZnQsIHJpZ2h0ID0gc29ja2V0LnNvY2tldHBhaXIoKQogICAgdHJ5OgogICAgICAgIGxlZnQuc2VuZGFsbChiJ2ZpeHR1cmUnKQogICAgICAgIGFzc2VydCByaWdodC5yZWN2KDcpID09IGInZml4dHVyZScKICAgIGZpbmFsbHk6CiAgICAgICAgbGVmdC5jbG9zZSgpCiAgICAgICAgcmlnaHQuY2xvc2UoKQogICAgKG91dHB1dCAvICdvcmRpbmFyeS13cml0ZS50eHQnKS53cml0ZV90ZXh0KCdhbGxvd2VkIG91dHB1dFxuJykKICAgIHdpdGggbXVsdGlwcm9jZXNzaW5nLmdldF9jb250ZXh0KCdmb3JrJykuUG9vbCgyKSBhcyBwb29sOgogICAgICAgIHdvcmtlcnMgPSBwb29sLm1hcCh3b3JrZXIsIFsxMCwgMjBdKQogICAgYXNzZXJ0IFtyWyd2YWx1ZSddIGZvciByIGluIHdvcmtlcnNdID09IFsxMSwgMjFdCiAgICBhc3NlcnQgYWxsKHJbJ3VpZCddID09IDY1NTM0IGFuZCByWydpbnRlcm5ldF9zb2NrZXQnXVsnZGVuaWVkJ10gZm9yIHIgaW4gd29ya2VycykKICAgIChvdXRwdXQgLyAncmVuYW1lZC13cml0ZS50eHQnKS53cml0ZV90ZXh0KCd0ZW1wb3JhcnlcbicpCiAgICAob3V0cHV0IC8gJ3JlbmFtZWQtd3JpdGUudHh0JykucmVuYW1lKG91dHB1dCAvICdmaW5hbC13cml0ZS50eHQnKQogICAgKG91dHB1dCAvICdmaW5hbC13cml0ZS50eHQnKS51bmxpbmsoKQogICAgcmVzdWx0ID0gZGljdChjaGVja3M9Y2hlY2tzLCBpbnB1dF9yZWFkYWJsZT1UcnVlLCBvdXRwdXRfd3JpdGVfYWxsb3dlZD1UcnVlLAogICAgICAgICAgICAgICAgICBVTklYX3NvY2tldHBhaXJfYWxsb3dlZD1UcnVlLCBmb3JrX3Bvb2w9d29ya2VycywKICAgICAgICAgICAgICAgICAgbnVtZXJpY2FsX29yYWNsZV9jYWxsZWQ9RmFsc2UsIHN5bnRoZXRpY19maXh0dXJlc19vbmx5PVRydWUpCiAgICB3cml0ZShvdXRwdXQgLyAnc3ludGhldGljLWNoaWxkLXJlc3VsdC5qc29uJywgcmVzdWx0KQogICAgcHJpbnQoanNvbi5kdW1wcyhyZXN1bHQpLCBmbHVzaD1UcnVlKQoKCmRlZiBwYXJlbnQocm9vdCwgaGVscGVyKToKICAgIGFzc2VydCBzeXMucGxhdGZvcm0gPT0gJ2xpbnV4JyBhbmQgb3MuZ2V0ZXVpZCgpID09IDAKICAgIHJvb3QubWtkaXIoZXhpc3Rfb2s9RmFsc2UpCiAgICByb290LmNobW9kKDBvNzU1KQogICAgaW5wdXRzID0gcm9vdCAvICdpbnB1dHMnCiAgICBpbnB1dHMubWtkaXIobW9kZT0wbzc3NykKICAgIGlucHV0cy5jaG1vZCgwbzc3NykgICMgUHJvdmUgTGFuZGxvY2ssIGluZGVwZW5kZW50bHkgb2Ygb3JkaW5hcnkgbW9kZSBiaXRzLgogICAgb3JpZ2luYWwgPSBpbnB1dHMgLyAncm9vdC1vd25lZC50eHQnCiAgICBvcmlnaW5hbC53cml0ZV90ZXh0KCd1bmNoYW5nZWQgaW5wdXRcbicpCiAgICBvcmlnaW5hbC5jaG1vZCgwbzQ0NCkKICAgIHBlcm1pc3NpdmUgPSBpbnB1dHMgLyAncGVybWlzc2l2ZS50eHQnCiAgICBwZXJtaXNzaXZlLndyaXRlX3RleHQoJ3dvcmxkIHdyaXRhYmxlIGZpeHR1cmVcbicpCiAgICBwZXJtaXNzaXZlLmNobW9kKDBvNjY2KQogICAgb3V0cHV0ID0gcm9vdCAvICdvdXRwdXQnCiAgICBvdXRwdXQubWtkaXIobW9kZT0wbzc1NSkKICAgIG9zLmNob3duKG91dHB1dCwgNjU1MzQsIDY1NTM0KQogICAgcGlucyA9IHtzdHIocCk6IHNoYShwKSBmb3IgcCBpbiAob3JpZ2luYWwsIHBlcm1pc3NpdmUpfQogICAgZm9yIGZhbWlseSBpbiAoc29ja2V0LkFGX0lORVQsIHNvY2tldC5BRl9JTkVUNik6CiAgICAgICAgcyA9IHNvY2tldC5zb2NrZXQoZmFtaWx5LCBzb2NrZXQuU09DS19TVFJFQU0pCiAgICAgICAgcy5jbG9zZSgpCiAgICBlbnYgPSBkaWN0KG9zLmVudmlyb24sIFRNUERJUj1zdHIob3V0cHV0KSwgUFlUSE9ORE9OVFdSSVRFQllURUNPREU9JzEnKQogICAgY29tbWFuZCA9IFtzeXMuZXhlY3V0YWJsZSwgc3RyKGhlbHBlciksICctLXdyaXRhYmxlJywgc3RyKG91dHB1dCksCiAgICAgICAgICAgICAgICctLXdyaXRhYmxlJywgJy9kZXYvc2htJywgJy0tJywgc3lzLmV4ZWN1dGFibGUsCiAgICAgICAgICAgICAgIHN0cihQYXRoKF9fZmlsZV9fKS5yZXNvbHZlKCkpLCAnY2hpbGQnLCAnLS1yb290Jywgc3RyKHJvb3QpXQogICAgcCA9IHN1YnByb2Nlc3MucnVuKGNvbW1hbmQsIGNhcHR1cmVfb3V0cHV0PVRydWUsIGNsb3NlX2Zkcz1UcnVlLCBlbnY9ZW52KQogICAgKHJvb3QgLyAnY2hpbGQuc3Rkb3V0LmxvZycpLndyaXRlX2J5dGVzKHAuc3Rkb3V0KQogICAgKHJvb3QgLyAnY2hpbGQuc3RkZXJyLmxvZycpLndyaXRlX2J5dGVzKHAuc3RkZXJyKQogICAgcmVzdWx0ID0gZGljdChhY3R1YWxfY2hpbGRfcmV0dXJuY29kZT1wLnJldHVybmNvZGUsIGNvbW1hbmQ9Y29tbWFuZCwKICAgICAgICAgICAgICAgICAgaGVscGVyX1NIQTI1Nj1zaGEoaGVscGVyKSwgcHJvYmVfU0hBMjU2PXNoYShfX2ZpbGVfXyksCiAgICAgICAgICAgICAgICAgIGlucHV0X1NIQV9iZWZvcmU9cGlucywgaW5wdXRfU0hBX2FmdGVyPXtzdHIoZik6IHNoYShmKSBmb3IgZiBpbiAob3JpZ2luYWwsIHBlcm1pc3NpdmUpfSwKICAgICAgICAgICAgICAgICAgYmFzZWxpbmVfSVB2NF9JUHY2X3NvY2tldF9jcmVhdGlvbl9wYXNzZWQ9VHJ1ZSwKICAgICAgICAgICAgICAgICAgc3ludGhldGljX2ZpeHR1cmVzX29ubHk9VHJ1ZSwgbm9fdGVhY2hlcl9kYXRhX29wZW5lZD1UcnVlLAogICAgICAgICAgICAgICAgICBub19leHRyYV9jb250YWluZXJfcHJpdmlsZWdlcz1UcnVlLCBudW1lcmljYWxfb3JhY2xlX2NhbGxlZD1GYWxzZSwKICAgICAgICAgICAgICAgICAgYWN0dWFsX3RlYWNoZXJfbmFtZXNwYWNlX3F1YWxpZmllZD1GYWxzZSwgcmVhbF9zZXF1ZW5jZV9hZG1pdHRlZD1GYWxzZSkKICAgIHdyaXRlKHJvb3QgLyAncHJvYmUtcmVzdWx0Lmpzb24nLCByZXN1bHQpCiAgICBhc3NlcnQgcC5yZXR1cm5jb2RlID09IDAsIHAuc3RkZXJyLmRlY29kZShlcnJvcnM9J3JlcGxhY2UnKQogICAgYXNzZXJ0IHJlc3VsdFsnaW5wdXRfU0hBX2JlZm9yZSddID09IHJlc3VsdFsnaW5wdXRfU0hBX2FmdGVyJ10KICAgIGFzc2VydCAob3V0cHV0IC8gJ3N5bnRoZXRpYy1jaGlsZC1yZXN1bHQuanNvbicpLmlzX2ZpbGUoKQogICAgcHJpbnQoanNvbi5kdW1wcyhyZXN1bHQpLCBmbHVzaD1UcnVlKQoKCmlmIF9fbmFtZV9fID09ICdfX21haW5fXyc6CiAgICBhcCA9IGFyZ3BhcnNlLkFyZ3VtZW50UGFyc2VyKCkKICAgIGFwLmFkZF9hcmd1bWVudCgnbW9kZScsIGNob2ljZXM9WydwYXJlbnQnLCAnY2hpbGQnXSkKICAgIGFwLmFkZF9hcmd1bWVudCgnLS1yb290JywgdHlwZT1QYXRoLCByZXF1aXJlZD1UcnVlKQogICAgYXAuYWRkX2FyZ3VtZW50KCctLWhlbHBlcicsIHR5cGU9UGF0aCwgZGVmYXVsdD1QYXRoKF9fZmlsZV9fKS53aXRoX25hbWUoJ3Jlc3RyaWN0X251bWVyaWNhbF9jaGlsZC5weScpKQogICAgYXJncyA9IGFwLnBhcnNlX2FyZ3MoKQogICAgaWYgYXJncy5tb2RlID09ICdjaGlsZCc6CiAgICAgICAgY2hpbGQoYXJncy5yb290KQogICAgZWxzZToKICAgICAgICBwYXJlbnQoYXJncy5yb290LCBhcmdzLmhlbHBlcikK'}}
PROFILE = {'key': '5090', 'host': '10.100.34.130-5090', 'GPU_name_contains': '5090', 'workers': {'10.100.34.130-5090:gpu0,1,2,3': [0, 1, 2, 3], '10.100.34.130-5090:gpu4,5,6,7': [4, 5, 6, 7]}, 'task_name': 'teacher1337 5090 four-card resource and synthetic isolation once 20261110'}
DEST = 'http://10.100.34.118:8081'


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError as exc:
        return dict(unavailable=type(exc).__name__)


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, (args[0], result.stderr[-2000:])
    return result.stdout


def resource_observation():
    mounts = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        a, b = line.split(' - ', 1)
        left, right = a.split(), b.split()
        mounts.append(dict(mountpoint=left[4].replace('\\040', ' '),
                           filesystem=right[0], options=left[5]))
    disks = []
    for path in map(Path, ['/', '/tmp', '/dev/shm', '/clearml_agent_cache']):
        if not path.exists():
            continue
        resolved = path.resolve()
        matches = [m for m in mounts if resolved == Path(m['mountpoint']) or resolved.is_relative_to(m['mountpoint'])]
        mount = max(matches, key=lambda m: len(Path(m['mountpoint']).parts))
        usage = shutil.disk_usage(path)
        disks.append(dict(path=str(path), resolved=str(resolved), device=path.stat().st_dev,
                          free_bytes=usage.free, total_bytes=usage.total, mount=mount,
                          native_disk_candidate=mount['filesystem'] in ('ext4', 'xfs', 'btrfs')))
    versions = {}
    for name in ['numpy', 'scipy', 'torch', 'clearml']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(CPU=dict(logical_count=os.cpu_count(), affinity=sorted(os.sched_getaffinity(0)),
                         load_average=list(os.getloadavg()),
                         cgroup={p: read(p) for p in ['/proc/self/cgroup', '/sys/fs/cgroup/cpu.max',
                            '/sys/fs/cgroup/cpuset.cpus.effective', '/sys/fs/cgroup/cpu/cpu.cfs_quota_us',
                            '/sys/fs/cgroup/cpu/cpu.cfs_period_us']}),
                memory=dict(meminfo=read('/proc/meminfo'), pressure=read('/proc/pressure/memory'),
                            cgroup={p: read(p) for p in ['/sys/fs/cgroup/memory.max',
                              '/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory.events',
                              '/sys/fs/cgroup/memory/memory.limit_in_bytes',
                              '/sys/fs/cgroup/memory/memory.usage_in_bytes']}),
                filesystems=disks, runtime=dict(python=platform.python_version(), packages=versions,
                    machine=platform.machine(), kernel=platform.release(), executable=sys.executable),
                logical_namespace_exists={p: Path(p).exists() for p in
                    ['/Volumes/Data/test/recover-before-fuse', '/inputs', '/sample', '/job',
                     '/runtime', '/output', '/factor-source', '/reference']})


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    from clearml import Task
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
        task_name=PROFILE['task_name'], reuse_last_task_id=False,
        auto_connect_frameworks=False, auto_connect_arg_parser=False, output_uri=DEST)
    report = dict(started=datetime.datetime.now().astimezone().isoformat(), task_id=task.id,
                  worker=os.environ.get('CLEARML_WORKER_ID'), profile=PROFILE['key'],
                  entry_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  synthetic_only=True, teacher_data_opened=False, numeric_oracle_called=False,
                  new_resource_caps=False, CUDA_disabled=False,
                  host_security_policy_modified=False, extra_privileges_requested=False,
                  actual_teacher_namespace_qualified=False, automatic_retry=False)
    report_path = Path.cwd() / ('four-card-route-' + task.id + '.json')
    root = None
    error = None
    try:
        report.update(resource_observation())
        worker = report['worker']
        assert worker in PROFILE['workers'] and os.geteuid() == 0
        tree = ET.fromstring(command(['nvidia-smi', '-q', '-x']))
        rows = [dict(uuid=g.findtext('uuid'), minor=int(g.findtext('minor_number')),
                     name=g.findtext('product_name'), total_memory=g.findtext('fb_memory_usage/total'),
                     used_memory=g.findtext('fb_memory_usage/used')) for g in tree.findall('gpu')]
        text = command(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'])
        processes = []
        for line in text.splitlines():
            if line.strip():
                parts = [x.strip() for x in line.split(',')]
                assert len(parts) == 3
                processes.append(dict(uuid=parts[0], pid=int(parts[1]), used_memory=parts[2]))
        report.update(gpus=rows, compute_processes=processes)
        assert len(rows) == len({r['uuid'] for r in rows}) == 4
        assert {r['minor'] for r in rows} == set(PROFILE['workers'][worker])
        assert all(PROFILE['GPU_name_contains'] in r['name'] and r['uuid'].startswith('GPU-') for r in rows)
        assert not {p['uuid'] for p in processes}.intersection(r['uuid'] for r in rows)
        report['physical_four_card_group_idle_at_observation'] = True
        base = Path('/clearml_agent_cache')
        assert base.is_dir() and not base.is_symlink()
        assert shutil.disk_usage(base).free > 8 * 1024**3 + 32 * 1024**2
        root = base / ('rbf1337-four-card-synthetic-' + task.id)
        root.mkdir(mode=0o755, exist_ok=False)
        root.chmod(0o755)
        controls = root / 'controls'
        controls.mkdir(mode=0o755)
        for name, spec in SOURCES.items():
            assert Path(name).name == name and name.endswith('.py')
            raw = base64.b64decode(spec['base64'], validate=True)
            assert len(raw) == spec['bytes'] and hashlib.sha256(raw).hexdigest() == spec['sha256']
            path = controls / name
            with path.open('xb') as stream:
                stream.write(raw)
            path.chmod(0o444)
        result = subprocess.run([sys.executable, '-B', str(controls / 'probe_child_restrictions.py'),
                   'parent', '--root', str(root / 'attempt-once'),
                   '--helper', str(controls / 'restrict_numerical_child.py')],
                   capture_output=True, close_fds=True, timeout=90,
                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        for suffix, raw in [('stdout', result.stdout), ('stderr', result.stderr)]:
            with (root / ('parent.' + suffix + '.log')).open('xb') as stream:
                stream.write(raw)
        report['actual_probe_parent_exit_code'] = result.returncode
        assert result.returncode == 0, result.stderr.decode(errors='replace')[-6000:]
        child = root / 'attempt-once'
        proof = json.loads((child / 'probe-result.json').read_bytes())
        checks = json.loads((child / 'output/synthetic-child-result.json').read_bytes())
        restrictions = json.loads((child / 'child.stderr.log').read_text())['child_restrictions']
        assert proof['actual_child_returncode'] == 0 and proof['input_SHA_before'] == proof['input_SHA_after']
        assert proof['helper_SHA256'] == SOURCES['restrict_numerical_child.py']['sha256']
        assert proof['probe_SHA256'] == SOURCES['probe_child_restrictions.py']['sha256']
        assert len(checks['checks']) == 14 and all(v['denied'] is True for v in checks['checks'].values())
        assert checks['input_readable'] and checks['output_write_allowed'] and checks['UNIX_socketpair_allowed']
        assert len(checks['fork_pool']) == 2
        assert restrictions['landlock_abi'] >= 3 and restrictions['after']['NoNewPrivs'] == '1'
        assert restrictions['after']['Seccomp'] == '2'
        assert all(int(restrictions['after'][k], 16) == 0 for k in ('CapInh', 'CapPrm', 'CapEff', 'CapAmb'))
        report.update(status='synthetic_child_isolation_passed', proof=proof, child_checks=checks,
                      restrictions=restrictions, real_sequence_admitted=False)
    except BaseException as exc:
        error = exc
        report.update(status='failed_preserve_no_retry', error_type=type(exc).__name__, error=str(exc))
    finally:
        report['finished'] = datetime.datetime.now().astimezone().isoformat()
        save(report_path, report)
        files = [('report.json', report_path)]
        if root:
            files.extend((p.relative_to(root).as_posix().replace('/', '__'), p)
                         for p in sorted(root.rglob('*')) if p.is_file())
        for name, path in files:
            assert path.stat().st_size < 1024**2
            assert task.upload_artifact(name, artifact_object=str(path), delete_after_upload=False,
                                        wait_on_upload=True, retries=0)
    if error is not None:
        raise error
    task.close()


if __name__ == '__main__':
    main()
