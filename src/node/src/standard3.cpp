#include "direct_app.hpp"

int main(int argc, char ** argv)
{
  return Application::run_direct_autoaim_main(
    argc, argv, "Standard3", "standard3_node", "src/config/standard3.yaml");
}
