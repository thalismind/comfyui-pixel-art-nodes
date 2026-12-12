"""Print one version's CHANGELOG.md section as plain text for the registry's version history.

    python .github/scripts/changelog_section.py 0.1.1 > registry-changelog.txt
"""

import re
import sys

version = sys.argv[1]
text = open("CHANGELOG.md", encoding="utf-8").read()
match = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", text, re.S | re.M)
if not match:
    sys.exit(f"no CHANGELOG.md section for {version}")
groups, heading = [], None
for line in match.group(1).splitlines():
    line = line.strip()
    if line.startswith("### "):
        heading = line[4:]
        groups.append((heading, []))
    elif line.startswith("- ") and groups:
        groups[-1][1].append(line[2:].replace("`", "").rstrip("."))
    elif line and groups and groups[-1][1]:
        groups[-1][1][-1] += " " + line.replace("`", "").rstrip(".")
print(" ".join(f"{h}: {'; '.join(items)}." for h, items in groups if items))
