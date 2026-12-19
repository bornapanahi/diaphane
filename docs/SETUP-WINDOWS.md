# Setting up Windows for Diaphane

You need four tools. Each line below installs one using **winget**, the
package installer built into Windows 10 and 11.

| Tool | What it does |
|------|--------------|
| Visual Studio Build Tools | The C++ compiler (turns `.cpp` files into a program) |
| CMake | Writes the build instructions for the compiler |
| Git | Tracks changes and syncs with GitHub |
| Python | Only for exporting model weights and checking results |

## 1. Open a terminal

Press **Start**, type **Terminal**, right-click it, choose **Run as administrator**.

## 2. Install the tools

Paste these one at a time and wait for each to finish.

```powershell
winget install --id Git.Git -e
winget install --id Kitware.CMake -e
winget install --id Python.Python.3.13 -e
winget install --id Microsoft.VisualStudio.BuildTools -e --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

The last one is big (a few GB) and can take 10 to 20 minutes.
Python 3.13 is chosen because the weight-export libraries support it well.

## 3. Close the terminal and open a new one

New programs are only visible to terminals opened after the install.
A normal (non-admin) terminal is fine from now on.

## 4. Check everything worked

```powershell
git --version
cmake --version
python --version
```

Each should print a version number. For the compiler, open
**Developer PowerShell for VS** from the Start menu and run `cl`. It should
print "Microsoft (R) C/C++ Optimizing Compiler". (You do not need this
window to build; CMake finds the compiler by itself.)

## 5. Tell Git who you are

```powershell
git config --global user.name "Borna Panahi"
git config --global user.email "337954037+bornapanahi@users.noreply.github.com"
```

The noreply address keeps your real email private on GitHub.

## 6. Get the code and build it

```powershell
cd $HOME\Desktop
git clone https://github.com/bornapanahi/diaphane
cd diaphane
cmake -S . -B build
cmake --build build --config Release
.\build\Release\diaphane.exe
```

You should see:

```
Diaphane: an LLM inference engine you can see through.
Nothing to run yet. Phase 1 adds the model.
```

That means the whole toolchain works.

## If something goes wrong

- **"winget is not recognized":** install "App Installer" from the Microsoft Store.
- **"cmake is not recognized":** close the terminal and open a new one.
- **CMake says "No CMAKE_CXX_COMPILER could be found":** the Build Tools
  install was missing the C++ workload. Re-run the last winget line.
- **`python` opens the Microsoft Store:** open Settings, search
  "App execution aliases", and turn off the two Python entries.
