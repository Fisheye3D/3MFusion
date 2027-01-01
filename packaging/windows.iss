; Inno Setup 6 script. Build the app first (pyinstaller packaging/3mfusion.spec), then: ISCC packaging\windows.iss
#define Version "0.6.0"
[Setup]
AppId={{7B0B7B52-5B9F-4C0C-9B5D-3F1D8E6A2C11}
AppName=3MFusion
AppVersion={#Version}
AppPublisher=Fisheye3D
DefaultDirName={autopf}\3MFusion
DefaultGroupName=3MFusion
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile=..\LICENSE
SetupIconFile=assets\3mfusion.ico
UninstallDisplayIcon={app}\3MFusion.exe
OutputDir=..\release
OutputBaseFilename=3MFusion_Windows_Installer_V{#Version}-beta_x64
Compression=lzma2
SolidCompression=yes
ChangesAssociations=yes
[Files]
Source: "..\dist\3MFusion\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
Source: "..\docs\3MFusion-Guide.pdf"; DestDir: "{app}"; Flags: ignoreversion
[Icons]
Name: "{group}\3MFusion guide"; Filename: "{app}\3MFusion-Guide.pdf"
Name: "{group}\3MFusion"; Filename: "{app}\3MFusion.exe"
Name: "{autodesktop}\3MFusion"; Filename: "{app}\3MFusion.exe"; Tasks: desktop
[Tasks]
Name: desktop; Description: "Create a desktop shortcut"; Flags: unchecked
[UninstallDelete]
; The calculations that the app compiled for this processor
Type: filesandordirs; Name: "{localappdata}\3MFusion\compiled"
[Registry]
; Only the project format is taken over. 3MF, STL and OBJ keep their current program.
Root: HKA; Subkey: "Software\Classes\.3mfusion"; ValueType: string; ValueData: "3MFusion.Project"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\3MFusion.Project"; ValueType: string; ValueData: "3MFusion project"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\3MFusion.Project\shell\open\command"; ValueType: string; ValueData: """{app}\3MFusion.exe"" ""%1"""
[Run]
Filename: "{app}\3MFusion.exe"; Description: "Start 3MFusion"; Flags: nowait postinstall skipifsilent
