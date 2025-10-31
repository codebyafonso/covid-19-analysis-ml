@echo off
echo 🏥 Iniciando Aplicacao COVID-19 ML...
echo.

echo 🔍 Verificando integridade do projeto...
python check_project.py
echo.

echo 🚀 Iniciando Streamlit...
echo 📱 A aplicacao abrira automaticamente no navegador
echo 🌐 URL: http://localhost:8501
echo.
echo ⏹️  Para parar a aplicacao, pressione Ctrl+C
echo.

python -m streamlit run main.py