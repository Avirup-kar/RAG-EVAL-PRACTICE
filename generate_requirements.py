
import json
import subprocess

result = subprocess.run(
    ["pipdeptree", "--warn", "silence", "--json"],
    capture_output=True,
    text=True,
    check=True
)

packages = json.loads(result.stdout)

# Find packages referenced as dependencies
dependencies = set()

for package in packages:
    for dep in package.get("dependencies", []):
        dependencies.add(dep["package_name"].lower().replace("_", "-"))

# Keep only root-level packages
roots = [
    package for package in packages
    if package["package"]["package_name"].lower().replace("_", "-")
    not in dependencies
]

with open("requirements.txt", "w") as f:
    for package in sorted(roots, key=lambda p: p["package"]["package_name"].lower()):
        name = package["package"]["package_name"]
        version = package["package"]["installed_version"]
        f.write(f"{name}=={version}\n")

print(f"Found {len(roots)} root-level packages.")
print("Saved to requirements.txt")
