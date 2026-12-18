class LogSonifier < Formula
  include Language::Python::Virtualenv

  desc "Real-time procedural ambient audio monitor for terminal log streams"
  homepage "https://github.com/huseyin-tutak/log-sonifier"
  url "https://github.com/huseyin-tutak/log-sonifier/archive/refs/tags/v2.0.1.tar.gz"
  license "MIT"

  depends_on "portaudio"
  depends_on "python@3.12"

  def install
    virtualenv_install_with_resources
  end

  test do
    output = pipe_output("#{bin}/log-sonifier --no-audio --summary", "INFO hello\n")
    assert_match "INFO hello", output
  end
end
