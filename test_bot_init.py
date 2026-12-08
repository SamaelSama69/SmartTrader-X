import sys
sys.path.insert(0, 'Z:\\Sham_5\\SmartTrader-X')
from auto_bot import AutonomousBot

# Test initialization and regime config
bot = AutonomousBot(mode='paper')
print('Bot initialized successfully')
print('Regime weights:')
for regime, config in bot.regime_strategy_weights.items():
    print('  ' + regime + ': primary=' + config['primary'] + ', secondary=' + str(config.get('secondary')) + ', size_mult=' + str(config['position_size_mult']))
print('Current regime: ' + str(bot.current_regime))