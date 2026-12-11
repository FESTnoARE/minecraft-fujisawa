// RegionMap launcher: prepares the Python environment with uv, starts the backend,
// opens the dashboard and shuts everything down cleanly (the backend stops BDS).
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
)

var version = "dev"

type options struct {
	appDir, dataDir, host string
	port                  int
	noBrowser, resetToken bool
	installService        bool
	desktop               bool
}

var logw io.Writer = os.Stdout

func logf(format string, a ...any) {
	fmt.Fprintf(logw, time.Now().Format("15:04:05 ")+format+"\n", a...)
}

func main() {
	o := options{}
	flag.StringVar(&o.appDir, "app", "", "application folder (default: folder of this program)")
	flag.StringVar(&o.dataDir, "data", "", "data folder (default: <app>/data)")
	flag.StringVar(&o.host, "host", "", "listen address: 0.0.0.0 = LAN (default from settings), 127.0.0.1 = this PC only")
	flag.IntVar(&o.port, "port", 8765, "port of the dashboard")
	flag.BoolVar(&o.noBrowser, "no-browser", false, "do not open the browser")
	flag.BoolVar(&o.resetToken, "reset-token", false, "create a new access token")
	flag.BoolVar(&o.installService, "install-service", false, "Linux: start RegionMap automatically at login (systemd user service)")
	flag.BoolVar(&o.desktop, "desktop", false, "Linux: add a desktop / menu shortcut")
	showVersion := flag.Bool("version", false, "print the version")
	flag.Parse()
	if *showVersion {
		fmt.Println("RegionMap launcher", version)
		return
	}
	if err := run(o); err != nil {
		logf("エラー: %v", err)
		if runtime.GOOS == "windows" {
			fmt.Println("\nEnter キーで閉じます")
			bufio.NewReader(os.Stdin).ReadString('\n')
		}
		os.Exit(1)
	}
}

func run(o options) error {
	if o.appDir == "" {
		exe, err := os.Executable()
		if err != nil {
			return err
		}
		exe, _ = filepath.EvalSymlinks(exe)
		o.appDir = filepath.Dir(exe)
	}
	o.appDir, _ = filepath.Abs(o.appDir)
	if _, err := os.Stat(filepath.Join(o.appDir, "pyproject.toml")); err != nil {
		return fmt.Errorf("アプリのフォルダが見つかりません(%s に pyproject.toml がありません)", o.appDir)
	}
	if o.dataDir == "" {
		o.dataDir = filepath.Join(o.appDir, "data")
	}
	os.MkdirAll(filepath.Join(o.dataDir, "logs"), 0o755)
	if f, err := os.OpenFile(filepath.Join(o.dataDir, "logs", "launcher.log"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644); err == nil {
		defer f.Close()
		logw = io.MultiWriter(os.Stdout, f)
	}
	logf("RegionMap %s (%s/%s)  app: %s", version, runtime.GOOS, runtime.GOARCH, o.appDir)

	if o.installService {
		return installService(o)
	}
	if o.desktop {
		return installDesktop(o)
	}

	// already running? -> just open the dashboard
	if healthy(o.port) {
		logf("RegionMap は既に動いています")
		openDashboard(o)
		return nil
	}
	py, err := ensureEnv(o)
	if err != nil {
		return err
	}
	args := []string{"-m", "regionmap.app", "--port", strconv.Itoa(o.port), "--data", o.dataDir}
	if o.host != "" {
		args = append(args, "--host", o.host)
	}
	if o.resetToken {
		args = append(args, "--reset-token")
	}
	cmd := exec.Command(py, args...)
	cmd.Dir = o.appDir
	cmd.Stdout, cmd.Stderr = logw, logw
	cmd.Env = append(os.Environ(), "PYTHONUNBUFFERED=1", "PYTHONIOENCODING=utf-8")
	prepareChild(cmd)
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("バックエンドを起動できません: %w", err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()

	ok := false
	for i := 0; i < 240 && !ok; i++ {
		select {
		case err := <-done:
			return fmt.Errorf("バックエンドが終了しました: %v(logs/launcher.log を確認してください)", err)
		case <-time.After(250 * time.Millisecond):
			ok = healthy(o.port)
		}
	}
	if !ok {
		stopChild(cmd, done)
		return errors.New("バックエンドが 60 秒以内に起動しませんでした")
	}
	printAccess(o)
	openDashboard(o)

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt, syscall.SIGTERM)
	onConsoleClose(func() { sig <- syscall.SIGTERM })
	select {
	case s := <-sig:
		logf("終了します(%v)… サーバーのワールドを保存しています", s)
		stopChild(cmd, done)
	case err := <-done:
		if err != nil {
			return fmt.Errorf("バックエンドが異常終了しました: %v", err)
		}
	}
	logf("終了しました")
	return nil
}

func healthy(port int) bool {
	c := http.Client{Timeout: 700 * time.Millisecond}
	r, err := c.Get(fmt.Sprintf("http://127.0.0.1:%d/api/health", port))
	if err != nil {
		return false
	}
	defer r.Body.Close()
	var v struct {
		App string `json:"app"`
	}
	return json.NewDecoder(r.Body).Decode(&v) == nil && v.App == "regionmap"
}

// ensureEnv runs `uv sync` when the environment is missing or uv.lock changed.
func ensureEnv(o options) (string, error) {
	venv := filepath.Join(o.appDir, ".venv")
	py := filepath.Join(venv, "bin", "python")
	if runtime.GOOS == "windows" {
		py = filepath.Join(venv, "Scripts", "python.exe")
	}
	lock, err := os.ReadFile(filepath.Join(o.appDir, "uv.lock"))
	if err != nil {
		return "", fmt.Errorf("uv.lock がありません: %w", err)
	}
	sum := sha256.Sum256(lock)
	want := hex.EncodeToString(sum[:])
	marker := filepath.Join(venv, ".regionmap-lock")
	if b, err := os.ReadFile(marker); err == nil && strings.TrimSpace(string(b)) == want {
		if _, err := os.Stat(py); err == nil {
			return py, nil
		}
	}
	uv, err := findUV(o)
	if err != nil {
		return "", err
	}
	logf("Python とライブラリを準備しています(初回は数分かかります)…")
	cmd := exec.Command(uv, "sync", "--frozen", "--no-dev", "--python", "3.12")
	cmd.Dir = o.appDir
	cmd.Stdout, cmd.Stderr = logw, logw
	cmd.Env = append(os.Environ(), "UV_PYTHON_PREFERENCE=only-managed")
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("環境の準備に失敗しました: %w", err)
	}
	os.WriteFile(marker, []byte(want), 0o644)
	return py, nil
}

func findUV(o options) (string, error) {
	name := "uv"
	if runtime.GOOS == "windows" {
		name = "uv.exe"
	}
	for _, p := range []string{filepath.Join(o.appDir, "bin", name), filepath.Join(o.appDir, name)} {
		if _, err := os.Stat(p); err == nil {
			return p, nil
		}
	}
	if p, err := exec.LookPath(name); err == nil {
		return p, nil
	}
	return "", errors.New("uv が見つかりません(配布 zip の bin フォルダにあるはずです)")
}

func token(o options) string {
	b, err := os.ReadFile(filepath.Join(o.dataDir, "token.txt"))
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

func openDashboard(o options) {
	if o.noBrowser {
		return
	}
	u := fmt.Sprintf("http://localhost:%d/", o.port)
	if t := token(o); t != "" {
		u += "?token=" + t // signs this PC in; the page removes it from the address bar
	}
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", u)
	case "darwin":
		cmd = exec.Command("open", u)
	default:
		cmd = exec.Command("xdg-open", u)
	}
	if err := cmd.Start(); err != nil {
		logf("ブラウザを開けませんでした。%s を開いてください", u)
	}
}

func printAccess(o options) {
	logf("ダッシュボード: http://localhost:%d/", o.port)
	addrs, _ := net.InterfaceAddrs()
	for _, a := range addrs {
		if ip, ok := a.(*net.IPNet); ok && ip.IP.To4() != nil && !ip.IP.IsLoopback() && ip.IP.IsPrivate() {
			logf("同じ LAN の端末から: http://%s:%d/  (合言葉: data/token.txt)", ip.IP, o.port)
		}
	}
	logf("止めるときは Ctrl+C(または、このウィンドウを閉じる)")
}

func stopChild(cmd *exec.Cmd, done chan error) {
	interruptChild(cmd)
	select {
	case <-done:
	case <-time.After(45 * time.Second):
		logf("時間内に終わらなかったため強制終了します")
		cmd.Process.Kill()
		<-done
	}
}

func installService(o options) error {
	if runtime.GOOS != "linux" {
		return errors.New("--install-service は Linux 用です(Windows はタスクスケジューラに登録してください)")
	}
	exe, _ := os.Executable()
	home, _ := os.UserHomeDir()
	dir := filepath.Join(home, ".config", "systemd", "user")
	os.MkdirAll(dir, 0o755)
	unit := fmt.Sprintf(`[Unit]
Description=RegionMap (Minecraft world generator and Bedrock server)
After=network-online.target

[Service]
ExecStart=%s --no-browser --app %s --data %s --port %d
KillSignal=SIGINT
TimeoutStopSec=60
Restart=on-failure

[Install]
WantedBy=default.target
`, exe, o.appDir, o.dataDir, o.port)
	if err := os.WriteFile(filepath.Join(dir, "regionmap.service"), []byte(unit), 0o644); err != nil {
		return err
	}
	for _, args := range [][]string{{"--user", "daemon-reload"}, {"--user", "enable", "--now", "regionmap.service"}} {
		if out, err := exec.Command("systemctl", args...).CombinedOutput(); err != nil {
			return fmt.Errorf("systemctl %v: %v %s", args, err, out)
		}
	}
	logf("登録しました。ログイン時に自動で起動します(停止: systemctl --user stop regionmap)")
	return nil
}

func installDesktop(o options) error {
	if runtime.GOOS != "linux" {
		return errors.New("--desktop は Linux 用です")
	}
	exe, _ := os.Executable()
	home, _ := os.UserHomeDir()
	dir := filepath.Join(home, ".local", "share", "applications")
	os.MkdirAll(dir, 0o755)
	entry := fmt.Sprintf("[Desktop Entry]\nType=Application\nName=RegionMap\nComment=現実の地図からマイクラのワールドを作る\nExec=%s\nTerminal=true\nCategories=Game;\n", exe)
	p := filepath.Join(dir, "regionmap.desktop")
	if err := os.WriteFile(p, []byte(entry), 0o755); err != nil {
		return err
	}
	logf("メニューに追加しました: %s", p)
	return nil
}
