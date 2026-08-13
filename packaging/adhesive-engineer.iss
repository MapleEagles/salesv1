#define MyAppName "胶粘剂工程师"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "Local"
#define MyAppExeName "start_hidden.vbs"

[Setup]
AppId={{82B83488-83FD-4BB5-A1CC-DA6B6D4F48D4}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\AdhesiveEngineer
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=..\release\installer
OutputBaseFilename=AdhesiveEngineerSetup
Compression=lzma
SolidCompression=yes
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName={#MyAppName}

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加快捷方式："; Flags: unchecked

[Files]
Source: "..\release\adhesive-engineer-portable\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Dirs]
Name: "{app}\data"; Flags: uninsneveruninstall
Name: "{app}\data\documents"; Flags: uninsneveruninstall
Name: "{app}\data\chroma"; Flags: uninsneveruninstall
Name: "{app}\data\database"; Flags: uninsneveruninstall
Name: "{app}\data\exports"; Flags: uninsneveruninstall
Name: "{app}\logs"; Flags: uninsneveruninstall

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{win}\System32\wscript.exe"; Parameters: """{app}\{#MyAppExeName}"""; WorkingDir: "{app}"
Name: "{group}\停止{#MyAppName}"; Filename: "{app}\stop_app.bat"; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{win}\System32\wscript.exe"; Parameters: """{app}\{#MyAppExeName}"""; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\PORTABLE_RELEASE_README.md"; Description: "查看本地部署说明"; Flags: postinstall shellexec skipifsilent
